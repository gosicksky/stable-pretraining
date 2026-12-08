"""Check saved COSTAR runs, replay validation, and summarize fixed tests."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import torch

from . import data
from .common import numerical_environment, read_json, require, sha, state_digest
from .common import utc_now, write_json
from .evaluation import (
    ARMS,
    PATIENCE,
    SSL_MAX_EPOCHS,
    STAGES,
    SUPERVISED_MAX_EPOCHS,
    counterfactual,
    factual_validation,
    restore,
)

SEEDS = data.PUBLISHED_SEEDS
IDENTITY = ("seed", "budget", "arm", "stage")


def case_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Identify one seed, budget, initialization arm, and evaluation stage.

    Args:
        row: Saved evaluation or selected-model record.

    Returns:
        The four-part case identity.
    """
    return tuple(row[name] for name in IDENTITY)


def check_cases(rows: list[dict[str, Any]]) -> None:
    """Require each of the twenty paired evaluation cases exactly once.

    Args:
        rows: Saved evaluation or selected-model records.
    """
    expected = {
        (seed, "full", arm, stage) for seed in SEEDS for arm in ARMS for stage in STAGES
    }
    require(len(rows) == len(expected), f"Expected exactly {len(expected)} cases.")
    require({case_key(row) for row in rows} == expected, "Missing or duplicate cases.")


def selected_cases(run: Path) -> list[dict[str, Any]]:
    """Read selections and resolve checkpoints inside the supplied run.

    Args:
        run: Directory containing certified development and stage reports.

    Returns:
        Twenty selected-model records with relocated checkpoint paths.
    """
    rows = []
    for record in read_json(run / "development.json"):
        seed = record["seed"]
        require(seed in SEEDS, "Unsupported seed.")
        for arm in ARMS:
            for stage in STAGES:
                saved = record["budgets"]["full"][arm][stage]
                directory = run / f"seed{seed}" / "full" / arm / stage
                report = read_json(directory / "report.json")
                require(
                    saved == report, "Development selection and stage report differ."
                )
                require(
                    report["seed"] == seed and report["stage"] == stage,
                    "Stage identity changed.",
                )
                rows.append(
                    {
                        **report,
                        "budget": "full",
                        "arm": arm,
                        "checkpoint": str(directory / "best.pt"),
                    }
                )
    check_cases(rows)
    return rows


def check_stage(directory: Path, report: dict[str, Any], *, ssl: bool) -> None:
    """Check first early stopping and validation-selected checkpoint provenance.

    Args:
        directory: Directory containing the stage curve and checkpoint.
        report: Recorded stage metadata and expected hashes.
        ssl: Whether the stage selects the last SSL epoch instead of supervised BEST.

    """
    curve_path = directory / "curve.json"
    require(sha(curve_path) == report["curve_sha256"], "Training curve changed.")
    curve = read_json(curve_path)
    cap = SSL_MAX_EPOCHS if ssl else SUPERVISED_MAX_EPOCHS
    require(0 < len(curve) <= cap, "A stage exceeds its epoch budget.")
    require(report["completed_epochs"] == len(curve), "Completed epoch count changed.")
    best, best_epoch, bad = math.inf, 0, 0
    for epoch, point in enumerate(curve, 1):
        require(
            point["epoch"] == epoch and bad < PATIENCE,
            "Invalid epoch/early-stop order.",
        )
        loss = point["validation"]["loss" if ssl else "release_validation_mse"]
        require(math.isfinite(loss), "Nonfinite validation loss.")
        if loss < best:
            best, best_epoch, bad = loss, epoch, 0
        else:
            bad += 1
        require(point["bad_epochs"] == bad, "Early-stop counter changed.")
    require(
        bad == PATIENCE or len(curve) == cap, "Training stopped before either limit."
    )
    require(
        report["bad_epochs"] == bad and report["best_loss"] == best,
        "Final training state changed.",
    )
    require(
        report["stopping_reason"] == ("patience20" if bad == PATIENCE else "epoch_cap"),
        "Stopping reason changed.",
    )
    selected = len(curve) if ssl else best_epoch
    require(report["selected_epoch"] == selected, "Wrong checkpoint selection.")
    require(
        report["selection"] == ("LAST" if ssl else "complete_model_BEST"),
        "Wrong checkpoint selection policy.",
    )
    if not ssl:
        require(
            report["validation"] == curve[selected - 1]["validation"],
            "Selected validation record changed.",
        )
    checkpoint = directory / ("last.pt" if ssl else "best.pt")
    require(sha(checkpoint) == report["checkpoint_sha256"], "Checkpoint changed.")


def audit_inputs(run: Path) -> list[dict[str, Any]]:
    """Verify the selected stage files and bind evaluation to its training data.

    Args:
        run: Directory containing development, protocol, and stage artifacts.

    Returns:
        The checked selected-model records.
    """
    protocol = read_json(run / "protocol.json")
    selected = selected_cases(run)
    for record in read_json(run / "development.json"):
        seed = record["seed"]
        ssl_dir = run / f"seed{seed}" / "ssl"
        require(
            read_json(ssl_dir / "report.json") == record["ssl"], "SSL report changed."
        )
        check_stage(ssl_dir, record["ssl"], ssl=True)
        check_manifest(protocol, seed)
    by_key = {case_key(case): case for case in selected}
    for seed in SEEDS:
        for arm in ARMS:
            source = by_key[(seed, "full", arm, "source")]
            target = by_key[(seed, "full", arm, "target")]
            require(
                target["initial_model_sha256"] == source["selected_model_sha256"],
                "The complete source model was not transferred to target fine-tuning.",
            )
            for case in (source, target):
                directory = Path(case["checkpoint"]).parent
                check_stage(directory, case, ssl=False)
                initial = torch.load(
                    directory / "initial.pt", map_location="cpu", weights_only=True
                )
                require(
                    state_digest(initial["state_dict"]) == case["initial_model_sha256"],
                    "Initial model changed.",
                )
    return selected


def check_manifest(protocol: dict[str, Any], seed: int) -> None:
    """Check that a cohort matches its training manifest.

    Args:
        protocol: Recorded training configuration with manifest checksums.
        seed: Cohort undergoing evaluation.
    """
    require(
        data.cohort_record(seed)["data_manifest_sha256"]
        == protocol["data_manifests"][str(seed)]["sha256"],
        f"Training data manifest changed for seed {seed}.",
    )


def compare_validation(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    """Require a factual replay to reproduce its recorded batch statistics.

    Args:
        actual: Statistics computed by the new factual validation pass.
        expected: Statistics saved when selecting the supervised checkpoint.
    """
    require(
        actual["target_count_per_horizon"] == expected["target_count_per_horizon"],
        "Validation replay counts changed.",
    )
    field = "squared_error_sum_per_horizon_and_outcome"
    require(
        torch.allclose(
            torch.tensor(actual[field], dtype=torch.float64),
            torch.tensor(expected[field], dtype=torch.float64),
            rtol=1e-10,
            atol=1e-8,
        ),
        "Validation replay SSE changed.",
    )
    require(
        actual["release_validation_mse"] == expected["release_validation_mse"],
        "Validation float32 selection loss changed.",
    )
    require(
        actual["batches"] == expected["batches"], "Validation batch proofs changed."
    )


def evaluate(run: Path, device: str) -> None:
    """Replay all factual validations before running the fixed target tests once.

    Args:
        run: Completed training directory without an existing evaluation directory.
        device: PyTorch device used for model inference.
    """
    output = run / "evaluation"
    require(
        not output.exists(),
        "Evaluation already exists; use summarize, not repeated inference.",
    )
    selected = audit_inputs(run)
    protocol = read_json(run / "protocol.json")
    output.mkdir()  # Atomic claim; an interrupted or competing run cannot repeat tests.
    bundles, replays, results, events = {}, [], [], []
    for case in selected:
        seed = case["seed"]
        if seed not in bundles:
            bundles[seed] = data.load_data(seed)
        model = restore(case, device)
        split = "source_val" if case["stage"] == "source" else "target_val"
        actual = factual_validation(model, bundles[seed].factual(split), device)
        compare_validation(actual, case["validation"])
        identity = {name: case[name] for name in IDENTITY}
        replays.append({**identity, "status": "passed", "metrics": actual})
        events.append(
            {**identity, "event": "validation_replay_passed", "utc": utc_now()}
        )
        write_json(output / "validation_replay.json", replays)
        write_json(output / "events.json", events)
        del model
    require(
        len(replays) == len(selected),
        "All validation replays must pass before testing.",
    )
    write_json(
        output / "test_gate.json",
        {"status": "passed", "validation_replays": len(replays)},
    )
    for case in selected:
        check_manifest(protocol, case["seed"])
        identity = {name: case[name] for name in IDENTITY}
        events.append({**identity, "event": "test_started", "utc": utc_now()})
        write_json(output / "events.json", events)
        model = restore(case, device)
        actual = counterfactual(model, device, case["seed"])
        check_manifest(protocol, case["seed"])
        results.append(
            {
                **identity,
                "checkpoint_sha256": case["checkpoint_sha256"],
                "metrics": actual,
            }
        )
        events.append({**identity, "event": "test_completed", "utc": utc_now()})
        write_json(output / "evaluation.json", results)
        write_json(output / "events.json", events)
        del model
    write_json(output / "complete.json", {"status": "complete", "tests": len(results)})


def summarize(evaluation_path: Path) -> dict[str, Any]:
    """Recompute the PR table from saved squared-error sums and counts.

    Args:
        evaluation_path: JSON file containing all twenty aggregate evaluation records.

    Returns:
        Full-precision per-seed values, group means, sample SDs, and relative changes.
    """
    records = read_json(evaluation_path)
    check_cases(records)
    values = {}
    seed_results = []
    for record in records:
        metric = record["metrics"]
        sse = metric["squared_error_sum_per_horizon_and_outcome"]
        counts = metric["target_count_per_horizon"]
        require(len(sse) == len(counts) == 11, "Expected eleven saved horizons.")
        rmse = []
        for pair, count in zip(sse, counts, strict=True):
            require(
                len(pair) == 2 and all(math.isfinite(x) and x >= 0 for x in pair),
                "Invalid per-outcome SSE.",
            )
            require(
                isinstance(count, int) and not isinstance(count, bool) and count > 0,
                "Invalid valid-origin count.",
            )
            rmse.append(math.sqrt(sum(pair) / count))
        value = mean(rmse[:6])
        if "mean_rmse6" in metric:
            require(
                math.isclose(value, metric["mean_rmse6"], rel_tol=1e-12, abs_tol=1e-12),
                "Saved aggregate disagrees with SSE/counts.",
            )
        values[case_key(record)] = value
        seed_results.append(
            {
                **{name: record[name] for name in IDENTITY},
                "rmse_h1_h6": value,
                "rmse_per_horizon": rmse,
            }
        )
    table = []
    for stage, label in (
        ("source", "Zero-shot"),
        ("target", "After target fine-tuning"),
    ):
        random = [values[(seed, "full", "random", stage)] for seed in SEEDS]
        ssl = [values[(seed, "full", "ssl", stage)] for seed in SEEDS]
        require(mean(random) > 0, "Relative RMSE change requires a positive baseline.")
        table.append(
            {
                "evaluation": label,
                "without_ssl_mean": mean(random),
                "without_ssl_sample_sd": stdev(random),
                "ssl_mean": mean(ssl),
                "ssl_sample_sd": stdev(ssl),
                "relative_change_percent": 100 * (mean(ssl) / mean(random) - 1),
            }
        )
    return {
        "seeds": list(SEEDS),
        "sample_sd_ddof": 1,
        "inference_performed": False,
        "table": table,
        "seed_results": seed_results,
    }


def format_table(summary: dict[str, Any]) -> str:
    """Format aggregate statistics as the four-column PR results table.

    Args:
        summary: Dictionary returned by summarize.

    Returns:
        Markdown table with the published rounding.
    """
    lines = [
        "| Target-domain evaluation | Without SSL | With SSL pretraining | Relative RMSE change |",
        "|---|---:|---:|---:|",
    ]
    for row in summary["table"]:
        lines.append(
            f"| {row['evaluation']} | {row['without_ssl_mean']:.5f} ± "
            f"{row['without_ssl_sample_sd']:.5f} | {row['ssl_mean']:.5f} ± "
            f"{row['ssl_sample_sd']:.5f} | {row['relative_change_percent']:+.3f}% |"
        )
    return "\n".join(lines)


def main() -> None:
    """Run the check, evaluate, or summarize command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--data-catalog", type=Path, required=True)
        if name == "evaluate":
            command.add_argument("--device", default="cuda")
    summary = commands.add_parser("summarize")
    summary.add_argument("--evaluation", type=Path, required=True)
    summary.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "summarize":
        result = summarize(args.evaluation)
        if args.output:
            require(not args.output.exists(), "Summary output already exists.")
            write_json(args.output, result)
        print(format_table(result))
        return
    data.configure_catalog(args.data_catalog)
    run = args.run_dir.resolve()
    if args.command == "check":
        audit = audit_inputs(run)
        print(f"Verified {len(audit)} selected models.")
    else:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        numerical_environment()
        evaluate(run, args.device)


if __name__ == "__main__":
    main()
