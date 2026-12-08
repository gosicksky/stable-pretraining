"""Train the paired COSTAR models for the five-seed MIMIC-III benchmark."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import time
from typing import Any

import torch
from torch import nn

from . import data
from .common import (
    finite_gradients,
    loader,
    move,
    numerical_environment,
    patient_order_digest,
    read_json,
    require,
    restore_rng,
    rng_state,
    save_checkpoint,
    seed_everything,
    sha,
    state_digest,
    tensor_state,
    write_json,
)
from .components import GitHubCOSTAR, OutcomeModel, batch_loss_proof, weighted_loss
from .evaluation import (
    ARMS,
    CONFIG,
    COUNTERFACTUAL_CHUNK_SIZE,
    PATIENCE,
    SSL_BATCH_SIZE,
    SSL_MAX_EPOCHS,
    STAGES,
    SUPERVISED_BATCH_SIZE,
    SUPERVISED_MAX_EPOCHS,
    VALIDATION_BATCH_SIZE,
    base_model,
    factual_validation,
    outcome_model,
    ssl_validation,
)


def _checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: Any,
    epoch: int,
    curve: list[dict[str, Any]],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "state_dict": tensor_state(model),
        "state_sha256": state_digest(tensor_state(model)),
        "optimizer": optimizer.state_dict(),
        "loader_rng": train_loader.generator.get_state(),
        "rng": rng_state(),
        "curve": curve,
        **extra,
    }


def pretrain(
    model: GitHubCOSTAR,
    bundle: data.DataBundle,
    output: Path,
    seed: int,
    device: str,
) -> dict[str, Any]:
    """Fit source SSL and restore the LAST online encoder for supervision."""
    initial = state_digest(tensor_state(model.encoder))
    if (output / "report.json").exists():
        report = read_json(output / "report.json")
        require(
            report["initial_encoder_sha256"] == initial
            and sha(output / "last.pt") == report["checkpoint_sha256"],
            "Completed SSL changed.",
        )
        checkpoint = torch.load(
            output / "last.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        print(f"Reuse completed SSL seed={seed}; no retraining.", flush=True)
        return report
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(1000 + seed)
    model.to(device).train()
    optimizer = model.configure_optimizers()
    train = bundle.ssl("source_train")
    validation = bundle.ssl("source_val")
    train_loader = loader(train, SSL_BATCH_SIZE, seed=1001 + seed, shuffle=True)
    curve, best, best_epoch, bad = [], float("inf"), 0, 0
    cap = SSL_MAX_EPOCHS
    epoch, start = 0, 1
    if (output / "last.pt").exists():
        checkpoint = torch.load(
            output / "last.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        train_loader.generator.set_state(checkpoint["loader_rng"])
        restore_rng(checkpoint["rng"])
        curve, epoch = checkpoint["curve"], checkpoint["epoch"]
        write_json(output / "curve.json", curve)
        best, best_epoch, bad = (
            checkpoint["best_loss"],
            checkpoint["best_epoch"],
            checkpoint["bad_epochs"],
        )
        if epoch == best_epoch:
            save_checkpoint(output / "best.pt", checkpoint)
        start = cap + 1 if bad >= PATIENCE else epoch + 1
        print(
            f"Resume incomplete SSL seed={seed} after saved epoch={epoch}.", flush=True
        )
    for epoch in range(start, cap + 1):
        started = time.perf_counter()
        model.train()
        total, patients, prefixes, batches = 0.0, 0, 0, []
        for batch in train_loader:
            batch = move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            result = model(batch, stage="fit")
            loss = result["loss"]
            require(bool(torch.isfinite(loss)), "Nonfinite SSL train loss.")
            loss.backward()
            require(finite_gradients(model), "Nonfinite SSL gradients.")
            optimizer.step()
            count = int(batch["valid_mask"].sum())
            total += float(loss.detach()) * len(batch["valid_mask"])
            patients += len(batch["valid_mask"])
            prefixes += count
            batches.append(
                {
                    "loss": float(loss.detach()),
                    "patients": len(batch["valid_mask"]),
                    "prefixes": count,
                }
            )
        validation_metrics = ssl_validation(model, validation, seed, device)
        value = validation_metrics["loss"]
        improved = value < best
        if improved:
            best, best_epoch, bad = value, epoch, 0
        else:
            bad += 1
        row = {
            "epoch": epoch,
            "train_loss": total / patients,
            "validation": validation_metrics,
            "train_batches": batches,
            "patient_order_sha256": patient_order_digest(train_loader),
            "optimizer_updates": epoch * len(train_loader),
            "ema_updates_total": int(model.ema_updates),
            "train_ema_updates": epoch * len(train_loader),
            "validation_ema_updates": epoch * len(validation_metrics["batches"]),
            "bad_epochs": bad,
            "seconds": time.perf_counter() - started,
        }
        require(
            int(model.ema_updates)
            == epoch * (len(train_loader) + len(validation_metrics["batches"])),
            "EMA is not exactly one per training and validation forward.",
        )
        curve.append(row)
        checkpoint = _checkpoint(
            model,
            optimizer,
            train_loader,
            epoch,
            curve,
            seed=seed,
            stage="ssl",
            best_epoch=best_epoch,
            best_loss=best,
            bad_epochs=bad,
        )
        save_checkpoint(output / "last.pt", checkpoint)
        if improved:
            save_checkpoint(output / "best.pt", checkpoint)
        write_json(output / "curve.json", curve)
        print(
            f"seed={seed} SSL epoch={epoch}/{cap} train={row['train_loss']:.6f} val={value:.6f} best={best_epoch} bad={bad}/{PATIENCE} seconds={row['seconds']:.1f}",
            flush=True,
        )
        if bad >= PATIENCE:
            break
    report = {
        "seed": seed,
        "stage": "ssl",
        "completed_epochs": epoch,
        "selected_epoch": epoch,
        "selection": "LAST",
        "best_epoch": best_epoch,
        "best_loss": best,
        "bad_epochs": bad,
        "stopping_reason": "patience20" if bad >= PATIENCE else "epoch_cap",
        "optimizer_updates": epoch * len(train_loader),
        "ema_updates_total": int(model.ema_updates),
        "train_ema_updates": epoch * len(train_loader),
        "validation_ema_updates": epoch * len(curve[-1]["validation"]["batches"]),
        "initial_encoder_sha256": initial,
        "selected_encoder_sha256": state_digest(tensor_state(model.encoder)),
        "checkpoint": str((output / "last.pt").resolve()),
        "checkpoint_sha256": sha(output / "last.pt"),
        "curve_sha256": sha(output / "curve.json"),
        "validation_batches_per_epoch": len(curve[-1]["validation"]["batches"]),
        "training_seed": 1000 + seed,
        "loader_seed": 1001 + seed,
        "steps_per_epoch": len(train_loader),
    }
    write_json(output / "report.json", report)
    return report


def supervise(
    model: OutcomeModel,
    dataset: Any,
    validation: Any,
    output: Path,
    seed: int,
    phase: str,
    device: str,
) -> dict[str, Any]:
    """Train one supervised stage and restore the complete validation BEST model."""
    require(phase in STAGES, "Invalid supervised stage.")
    if (output / "report.json").exists():
        report = read_json(output / "report.json")
        require(
            report["initial_model_sha256"] == state_digest(tensor_state(model))
            and sha(output / "best.pt") == report["checkpoint_sha256"],
            "Completed supervised checkpoint changed.",
        )
        checkpoint = torch.load(
            output / "best.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        print(
            f"Reuse completed stage seed={seed} phase={phase} {output}; no retraining.",
            flush=True,
        )
        return report
    output.mkdir(parents=True, exist_ok=True)
    seed_everything((3000 if phase == "source" else 4000) + seed)
    model.to(device).train()
    initial_state = tensor_state(model)
    initial_head = tensor_state(model.head)
    if (output / "initial.pt").exists():
        saved = torch.load(output / "initial.pt", map_location="cpu", weights_only=True)
        require(
            state_digest(saved["state_dict"]) == state_digest(initial_state),
            "Resumed stage initial state changed.",
        )
    else:
        save_checkpoint(
            output / "initial.pt",
            {"state_dict": initial_state, "head_sha256": state_digest(initial_head)},
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0)
    train_loader = loader(
        dataset,
        SUPERVISED_BATCH_SIZE,
        seed=(3001 if phase == "source" else 4001) + seed,
        shuffle=True,
    )
    curve, best, best_epoch, bad, updates = [], float("inf"), 0, 0, 0
    cap = SUPERVISED_MAX_EPOCHS
    epoch, start = 0, 1
    if (output / "last.pt").exists():
        checkpoint = torch.load(
            output / "last.pt", map_location="cpu", weights_only=True
        )
        require(
            checkpoint["initial_model_sha256"] == state_digest(initial_state),
            "Resume initialization differs.",
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        train_loader.generator.set_state(checkpoint["loader_rng"])
        restore_rng(checkpoint["rng"])
        curve, epoch = checkpoint["curve"], checkpoint["epoch"]
        write_json(output / "curve.json", curve)
        best, best_epoch, bad = (
            checkpoint["best_loss"],
            checkpoint["best_epoch"],
            checkpoint["bad_epochs"],
        )
        updates = curve[-1]["optimizer_updates"]
        if epoch == best_epoch:
            save_checkpoint(output / "best.pt", checkpoint)
        start = cap + 1 if bad >= PATIENCE else epoch + 1
        print(
            f"Resume incomplete supervised seed={seed} phase={phase} after saved epoch={epoch}.",
            flush=True,
        )
    for epoch in range(start, cap + 1):
        started = time.perf_counter()
        model.train()
        total, patients, batches = 0.0, 0, []
        for batch in train_loader:
            batch = move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch)
            loss = weighted_loss(prediction, batch["target"], batch["target_mask"])
            require(bool(torch.isfinite(loss)), "Nonfinite supervised train loss.")
            loss.backward()
            require(finite_gradients(model), "Nonfinite supervised gradients.")
            optimizer.step()
            updates += 1
            count = len(batch["valid_mask"])
            total += float(loss.detach()) * count
            patients += count
            proof = batch_loss_proof(
                prediction.detach(), batch["target"], batch["target_mask"]
            )
            require(
                proof["loss"] == float(loss.detach()), "Training loss proof differs."
            )
            batches.append(proof)
        validation_metrics = factual_validation(model, validation, device)
        value = validation_metrics["selection_loss"]
        improved = value < best
        if improved:
            best, best_epoch, bad = value, epoch, 0
        else:
            bad += 1
        row = {
            "epoch": epoch,
            "train_loss": total / patients,
            "validation": validation_metrics,
            "train_batches": batches,
            "patient_order_sha256": patient_order_digest(train_loader),
            "optimizer_updates": updates,
            "bad_epochs": bad,
            "seconds": time.perf_counter() - started,
        }
        curve.append(row)
        checkpoint = _checkpoint(
            model,
            optimizer,
            train_loader,
            epoch,
            curve,
            seed=seed,
            stage=phase,
            best_epoch=best_epoch,
            best_loss=best,
            bad_epochs=bad,
            initial_model_sha256=state_digest(initial_state),
            initial_head_sha256=state_digest(initial_head),
        )
        save_checkpoint(output / "last.pt", checkpoint)
        if improved:
            save_checkpoint(output / "best.pt", checkpoint)
        write_json(output / "curve.json", curve)
        print(
            f"seed={seed} {output.parent.parent.name}/{output.parent.name} {phase} epoch={epoch}/{cap} train={row['train_loss']:.6f} val={value:.8f} best={best_epoch} bad={bad}/{PATIENCE} seconds={row['seconds']:.1f}",
            flush=True,
        )
        if bad >= PATIENCE:
            break
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    report = {
        "seed": seed,
        "stage": phase,
        "patients": len(dataset),
        "completed_epochs": epoch,
        "selected_epoch": best_epoch,
        "selection": "complete_model_BEST",
        "best_loss": best,
        "bad_epochs": bad,
        "stopping_reason": "patience20" if bad >= PATIENCE else "epoch_cap",
        "optimizer_updates": updates,
        "initial_model_sha256": state_digest(initial_state),
        "initial_head_sha256": state_digest(initial_head),
        "selected_model_sha256": state_digest(tensor_state(model)),
        "checkpoint": str((output / "best.pt").resolve()),
        "checkpoint_sha256": sha(output / "best.pt"),
        "curve_sha256": sha(output / "curve.json"),
        "validation": curve[best_epoch - 1]["validation"],
        "training_seed": (3000 if phase == "source" else 4000) + seed,
        "loader_seed": (3001 if phase == "source" else 4001) + seed,
        "steps_per_epoch": len(train_loader),
    }
    write_json(output / "report.json", report)
    return report


def _reuse_ssl(source: Path, destination: Path, seed: int) -> None:
    report = read_json(source / "report.json")
    require(
        report["seed"] == seed
        and report["stage"] == "ssl"
        and report["selection"] == "LAST"
        and report["stopping_reason"] == "patience20",
        "Expected the recorded completed SSL stage for this seed.",
    )
    destination.mkdir(parents=True, exist_ok=True)
    for filename, checksum in (
        ("last.pt", report["checkpoint_sha256"]),
        ("curve.json", report["curve_sha256"]),
    ):
        require(sha(source / filename) == checksum, f"Reused SSL {filename} changed.")
        target = destination / filename
        if not target.exists():
            shutil.copyfile(source / filename, target)
        require(sha(target) == checksum, f"Existing SSL {filename} differs.")
    write_json(destination / "report.json", report)


def train(run: Path, device: str, reuse_ssl_from: Path | None = None) -> None:
    """Train all five paired seeds and record the selected model artifacts.

    Args:
        run: Output directory. Pass the same directory to resume a stopped run.
        device: Single PyTorch device used for model training.
        reuse_ssl_from: Optional original run directory with completed SSL
            checkpoints for seeds 17, 43, and 44.
    """
    seeds = data.PUBLISHED_SEEDS
    protocol = {
        "ssl_config": CONFIG,
        "seeds": list(seeds),
        "ssl_max_epochs": SSL_MAX_EPOCHS,
        "max_epochs": SUPERVISED_MAX_EPOCHS,
        "patience": PATIENCE,
        "ssl_batch_size": SSL_BATCH_SIZE,
        "supervised_batch_size": SUPERVISED_BATCH_SIZE,
        "validation_batch_size": VALIDATION_BATCH_SIZE,
        "counterfactual_chunk_size": COUNTERFACTUAL_CHUNK_SIZE,
        "device": device,
        "data_manifests": {
            str(seed): {"sha256": data.cohort_record(seed)["data_manifest_sha256"]}
            for seed in seeds
        },
        "reused_ssl_seeds": [17, 43, 44] if reuse_ssl_from else [],
    }
    protocol_path = run / "protocol.json"
    require(not (run / "development.json").exists(), "Training is already complete.")
    if protocol_path.exists():
        require(read_json(protocol_path) == protocol, "Resume protocol differs.")
    else:
        write_json(protocol_path, protocol)

    reports = []
    for seed in seeds:
        bundle = data.load_data(seed)
        output = run / f"seed{seed}"
        seed_everything(seed)
        base = base_model()
        initial_encoder = tensor_state(base.encoder)
        seed_everything(2000 + seed)
        initial_head = tensor_state(outcome_model(initial_encoder).head)
        ssl_output = output / "ssl"
        if reuse_ssl_from and seed in protocol["reused_ssl_seeds"]:
            require(
                read_json(reuse_ssl_from / "protocol.json")["data_manifests"][
                    str(seed)
                ]["sha256"]
                == protocol["data_manifests"][str(seed)]["sha256"],
                "Reused SSL was trained on a different prepared cohort.",
            )
            _reuse_ssl(reuse_ssl_from / f"seed{seed}" / "ssl", ssl_output, seed)
        ssl = pretrain(base, bundle, ssl_output, seed, device)
        ssl_encoder = tensor_state(base.encoder)
        del base

        arms = {}
        for arm in ARMS:
            encoder = initial_encoder if arm == "random" else ssl_encoder
            model = outcome_model(encoder, initial_head)
            arm_output = output / "full" / arm
            arms[arm] = {
                stage: supervise(
                    model,
                    bundle.factual(stage + "_train"),
                    bundle.factual(stage + "_val"),
                    arm_output / stage,
                    seed,
                    stage,
                    device,
                )
                for stage in STAGES
            }
        reports.append({"seed": seed, "ssl": ssl, "budgets": {"full": arms}})
    write_json(run / "development.json", reports)


def main() -> None:
    """Run the five paired training jobs from a local prepared-data catalog."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-catalog", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reuse-ssl-from", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    numerical_environment()
    data.configure_catalog(args.data_catalog)
    train(args.run_dir.resolve(), args.device, args.reuse_ssl_from)


if __name__ == "__main__":
    main()
