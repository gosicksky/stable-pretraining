"""Train the paired COSTAR models for the five-seed MIMIC-III benchmark."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import math
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt
from stable_pretraining.optim import create_optimizer

from . import data
from .common import (
    finite_gradients,
    loader,
    move,
    numerical_environment,
    read_json,
    require,
    restore_rng,
    rng_state,
    save_checkpoint,
    seed_everything,
    tensor_state,
    write_json,
)
from .components import OutcomeModel, weighted_loss
from .evaluation import (
    ARMS,
    CONFIG,
    COUNTERFACTUAL_CHUNK_SIZE,
    PATIENCE,
    SSL_BATCH_SIZE,
    SSL_MAX_EPOCHS,
    SSL_METHOD,
    STAGES,
    SUPERVISED_BATCH_SIZE,
    SUPERVISED_MAX_EPOCHS,
    VALIDATION_BATCH_SIZE,
    base_model,
    factual_validation,
    outcome_model,
    ssl_validation,
)

Batch = dict[str, torch.Tensor]


def _fit(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    batch_loss: Callable[[Batch], torch.Tensor],
    validate: Callable[[], dict[str, Any]],
    output: Path,
    *,
    seed: int,
    stage: str,
    device: str,
) -> dict[str, Any]:
    ssl = stage == "ssl"
    cap = SSL_MAX_EPOCHS if ssl else SUPERVISED_MAX_EPOCHS
    last_path, best_path = output / "last.pt", output / "best.pt"
    validation_key = "loss" if ssl else "selection_loss"
    curve = []
    best, best_epoch, bad, epoch = float("inf"), 0, 0, 0
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        require(
            checkpoint["seed"] == seed and checkpoint["stage"] == stage,
            "Checkpoint belongs to another seed or stage.",
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        train_loader.generator.set_state(checkpoint["loader_rng"])
        restore_rng(checkpoint["rng"])
        curve, epoch = checkpoint["curve"], checkpoint["epoch"]
        best, best_epoch, bad = (
            checkpoint["best_loss"],
            checkpoint["best_epoch"],
            checkpoint["bad_epochs"],
        )
        write_json(output / "curve.json", curve)
        # Recover if the last checkpoint was saved just before the best checkpoint.
        if not ssl and epoch == best_epoch:
            save_checkpoint(best_path, checkpoint)
        print(f"Resuming seed={seed} {stage} after epoch {epoch}.", flush=True)

    if bad < PATIENCE:
        for epoch in range(epoch + 1, cap + 1):
            model.train()
            total, patients = 0.0, 0
            for batch in train_loader:
                batch = move(batch, device)
                optimizer.zero_grad(set_to_none=True)
                loss = batch_loss(batch)
                require(bool(torch.isfinite(loss)), f"Nonfinite {stage} training loss.")
                loss.backward()
                require(
                    finite_gradients(model), f"Nonfinite {stage} training gradients."
                )
                optimizer.step()
                count = len(batch["valid_mask"])
                total += float(loss.detach()) * count
                patients += count

            validation = validate()
            value = validation[validation_key]
            require(math.isfinite(value), f"Nonfinite {stage} validation loss.")
            improved = value < best
            if improved:
                best, best_epoch, bad = value, epoch, 0
            else:
                bad += 1
            train_loss = total / patients
            curve.append(
                {"epoch": epoch, "train_loss": train_loss, "validation": validation}
            )
            checkpoint = {
                "seed": seed,
                "stage": stage,
                "epoch": epoch,
                "state_dict": tensor_state(model),
                "optimizer": optimizer.state_dict(),
                "loader_rng": train_loader.generator.get_state(),
                "rng": rng_state(),
                "curve": curve,
                "best_epoch": best_epoch,
                "best_loss": best,
                "bad_epochs": bad,
            }
            save_checkpoint(last_path, checkpoint)
            if improved and not ssl:
                save_checkpoint(best_path, checkpoint)
            write_json(output / "curve.json", curve)
            print(
                f"seed={seed} {output.parent.name}/{stage} epoch={epoch}/{cap} "
                f"train={train_loss:.6f} val={value:.6f} best={best_epoch} "
                f"patience={bad}/{PATIENCE}",
                flush=True,
            )
            if bad >= PATIENCE:
                break

    if not ssl:
        checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    return {
        "seed": seed,
        "stage": stage,
        "completed_epochs": epoch,
        "selected_epoch": epoch if ssl else best_epoch,
        "selection": "LAST" if ssl else "complete_model_BEST",
        "best_epoch": best_epoch,
        "best_loss": best,
        "stopping_reason": "patience" if bad >= PATIENCE else "epoch_cap",
    }


def pretrain(
    model: spt.COSTAR,
    bundle: data.DataBundle,
    output: Path,
    seed: int,
    device: str,
) -> dict[str, Any]:
    """Train source SSL and keep its last online encoder for supervision.

    Args:
        model: Library COSTAR model.
        bundle: Prepared source and target data for this seed.
        output: Directory for the SSL checkpoint and learning curve.
        seed: Published run seed.
        device: PyTorch device.

    Returns:
        Training and checkpoint selection metadata.
    """
    seed_everything(1000 + seed)
    model.to(device)
    train_loader = loader(
        bundle.ssl("source_train"), SSL_BATCH_SIZE, seed=1001 + seed, shuffle=True
    )
    validation = bundle.ssl("source_val")
    report = _fit(
        model,
        create_optimizer(
            model.parameters(with_callbacks=False), model.optim["optimizer"]
        ),
        train_loader,
        lambda batch: model(batch, stage="fit")["loss"],
        lambda: ssl_validation(model, validation, seed, device),
        output,
        seed=seed,
        stage="ssl",
        device=device,
    )
    return {**report, "ema_updates": model.ema_updates.item()}


def supervise(
    model: OutcomeModel,
    dataset: Dataset[Batch],
    validation: Dataset[Batch],
    output: Path,
    seed: int,
    stage: str,
    device: str,
) -> dict[str, Any]:
    """Train one supervised stage and load the complete validation-best model.

    Args:
        model: Outcome model with the encoder and prediction head.
        dataset: Factual training data for this stage.
        validation: Factual validation data for checkpoint selection.
        output: Directory for the stage checkpoints and learning curve.
        seed: Published run seed.
        stage: Source or target supervised stage.
        device: PyTorch device.

    Returns:
        Training and checkpoint selection metadata.
    """
    require(stage in STAGES, "Invalid supervised stage.")
    stage_seed = (3000 if stage == "source" else 4000) + seed
    seed_everything(stage_seed)
    model.to(device)
    return _fit(
        model,
        torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0),
        loader(dataset, SUPERVISED_BATCH_SIZE, seed=stage_seed + 1, shuffle=True),
        lambda batch: weighted_loss(
            model(batch), batch["target"], batch["target_mask"]
        ),
        lambda: factual_validation(model, validation, device),
        output,
        seed=seed,
        stage=stage,
        device=device,
    )


def train(run: Path, device: str) -> None:
    """Train all five paired seeds.

    Args:
        run: Output directory. Reuse it to resume an interrupted run.
        device: Single PyTorch device used for model training.
    """
    seeds = data.PUBLISHED_SEEDS
    protocol = {
        "ssl_method": SSL_METHOD,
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
        ssl = pretrain(base, bundle, output / "ssl", seed, device)
        ssl_encoder = tensor_state(base.encoder)
        del base

        arms = {}
        for arm in ARMS:
            encoder = initial_encoder if arm == "random" else ssl_encoder
            model = outcome_model(encoder, initial_head)
            arms[arm] = {
                stage: supervise(
                    model,
                    bundle.factual(stage + "_train"),
                    bundle.factual(stage + "_val"),
                    output / "full" / arm / stage,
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
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    numerical_environment()
    data.configure_catalog(args.data_catalog)
    train(args.run_dir.resolve(), args.device)


if __name__ == "__main__":
    main()
