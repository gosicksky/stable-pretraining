"""Prepare the cached official MIMIC-III cohorts for the COSTAR benchmark."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from examples.costar_validation import _factual_arrays, read_archive_collection

from .common import require, sha, write_json
from .data import PUBLISHED_SEEDS, validate_cohorts


def _patient_hashes(frame: Any, seed: int) -> list[str]:
    manager = getattr(frame, "_mgr", getattr(frame, "_data", None))
    _, axes = manager._constructor_args
    index = axes[1]
    subject = list(index.names).index("subject_id")
    values = index.levels[subject]
    identifiers = np.asarray(getattr(values, "data", getattr(values, "_data", None)))
    rows = identifiers[np.asarray(index.codes[subject])].reshape(-1, 100)
    require(
        bool((rows == rows[:, :1]).all()),
        "Stored patient rows do not form contiguous histories.",
    )
    return [
        hashlib.sha256(f"mimic-published-seed{seed}:{int(value)}".encode()).hexdigest()
        for value in rows[:, 0]
    ]


def _write_group(
    root: Path, name: str, arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    group = root / name
    group.mkdir()
    records = {}
    for key, array in arrays.items():
        path = group / f"{key}.npy"
        np.save(path, array, allow_pickle=False)
        records[key] = {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha(path),
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        }
    return records


def _counterfactual(
    dataset: Any, width: int, mean: np.ndarray, std: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    raw = dataset.data
    patients = np.asarray(raw["id_in_unexploded"], dtype=np.int64)
    origins = np.asarray(raw["sequence_lengths"], dtype=np.int64) - width
    clinical = raw["unexploded_vitals"]
    size = len(clinical)
    require(
        bool(((patients >= 0) & (patients < size)).all())
        and bool(((origins >= 0) & (origins + width <= 99)).all()),
        "Counterfactual patient indices or factual origins are invalid.",
    )
    last_origin = np.full(size, -1, dtype=np.int64)
    rows = np.full(size, -1, dtype=np.int64)
    for row, (patient, origin) in enumerate(zip(patients, origins, strict=True)):
        if origin > last_origin[patient]:
            last_origin[patient], rows[patient] = origin, row
    require(bool((rows >= 0).all()), "Some patients have no factual-prefix trajectory.")
    previous_treatments = raw["prev_treatments"][rows]
    previous_outcomes = raw["prev_unscaled_outputs"][rows]
    valid = np.arange(99)[None] <= last_origin[:, None]
    dynamic = np.concatenate(
        (clinical, previous_treatments, (previous_outcomes - mean) / std), axis=-1
    ).astype(np.float32)
    dynamic[~valid] = 0
    static = raw["static_features"][rows].astype(np.float32)
    base = {"dynamic_history": dynamic, "static_features": static, "valid_mask": valid}
    require(
        bool(np.isfinite(dynamic).all() and np.isfinite(static).all()),
        "Counterfactual histories must be finite.",
    )
    count = len(origins)
    plans = np.empty((count, width, 3), dtype=np.float32)
    targets = np.empty((count, width, 2), dtype=np.float32)
    mask = np.empty((count, width), dtype=bool)
    for start in range(0, count, 2048):
        end = min(start + 2048, count)
        indices = patients[start:end]
        prefix = np.arange(99)[None] <= origins[start:end, None]
        require(
            np.array_equal(
                raw["prev_treatments"][start:end][prefix],
                previous_treatments[indices][prefix],
            )
            and np.array_equal(
                raw["prev_unscaled_outputs"][start:end][prefix],
                previous_outcomes[indices][prefix],
            )
            and np.array_equal(
                raw["static_features"][start:end].astype(np.float32), static[indices]
            ),
            "A counterfactual case disagrees with its mode's factual base.",
        )
        times = origins[start:end, None] + np.arange(width)[None]
        samples = np.arange(start, end)[:, None]
        plans[start:end] = raw["current_treatments"][samples, times]
        targets[start:end] = (raw["unscaled_outputs"][samples, times] - mean) / std
        mask[start:end] = raw["active_entries"][samples, times, 0]
    require(
        bool(mask.all() and np.isfinite(plans).all() and np.isfinite(targets).all()),
        "Counterfactual targets or treatment plans are invalid.",
    )
    return base, {
        "patient_index": patients,
        "origin_index": origins,
        "future_treatments": plans,
        "target_standardized": targets,
        "target_mask": mask,
    }


def convert_collection(collection: Any, destination: Path, seed: int) -> None:
    """Export one passive archive cohort as the numeric benchmark data schema.

    Args:
        collection: Dataset graph opened by the repository's data-only reader.
        destination: Empty directory for numeric arrays and their manifest.
        seed: Published simulation seed to reproduce.
    """
    require(int(collection.seed) == seed, "The published cohort seed differs.")
    mean, std = (
        np.asarray(collection.train_scaling_params[key], dtype=np.float64)
        for key in ("output_means", "output_stds")
    )
    require(
        mean.shape == std.shape == (2,)
        and np.isfinite((mean, std)).all()
        and (std > 0).all(),
        "Invalid source outcome normalization.",
    )
    groups, splits = {}, {}
    for name, attribute in (
        ("source_train", "src_train_f"),
        ("source_val", "src_val_f"),
        ("target_train", "test_train_f"),
        ("target_val", "test_val_f"),
    ):
        dataset = getattr(collection, attribute)
        hashes = _patient_hashes(dataset.all_vitals, seed)
        indices = None
        if name == "target_train":
            pool_count = len(hashes)
            splits["target_train_pool"] = {
                "count": pool_count,
                "patient_hashes": hashes,
            }
            indices = np.random.RandomState(seed).choice(
                pool_count, int(0.1 * pool_count), replace=False
            )
            selected = indices.tolist()
            hashes = [hashes[i] for i in indices]
        arrays = _factual_arrays(dataset.data, mean, std, indices)
        arrays["static_features"] = np.ascontiguousarray(arrays["static_features"])
        require(
            len(hashes) == len(arrays["valid_mask"]),
            "Factual patient count changed.",
        )
        groups[name] = _write_group(destination, name, arrays)
        splits[name] = {
            "count": len(hashes),
            "patient_hashes": hashes,
            "valid_lengths": arrays["valid_mask"].sum(1).tolist(),
        }
    cases = {}
    for mode, dataset, width in (
        ("one_step", collection.test_cf_one_step, 1),
        ("sequential", collection.test_cf_treatment_seq, 11),
    ):
        base, labels = _counterfactual(dataset, width, mean, std)
        hashes = _patient_hashes(dataset.unexploded_all_vitals, seed)
        require(
            len(hashes) == len(base["valid_mask"]),
            "Counterfactual patient count changed.",
        )
        cases[mode] = {"patient_hashes": hashes}
        groups["counterfactual_base_" + mode] = _write_group(
            destination, "counterfactual_base_" + mode, base
        )
        groups["counterfactual_" + mode] = _write_group(
            destination, "counterfactual_" + mode, labels
        )
    manifest = {
        "schema_version": 1,
        "seed": seed,
        "data_seed": seed,
        "horizons": 11,
        "few_shot_fraction": 0.1,
        "few_shot_selection_indices": selected,
        "alignment_profile": "official_release",
        "time_alignment": "History uses published cached X_(j+1), A_(j-1), and Y_j.",
        "split_patient_sets_disjoint": True,
        "dimensions": {
            "covariate_dim": 25,
            "treatment_dim": 3,
            "outcome_dim": 2,
            "static_dim": 44,
            "history_length": 99,
        },
        "normalization": {
            "output_means": mean.tolist(),
            "output_stds": std.tolist(),
            "ddof": 1,
        },
        "splits": splits,
        "counterfactual": {
            **cases,
            "patient_count": len(hashes),
            "patient_hashes": hashes,
        },
        "array_groups": groups,
    }
    validate_cohorts(manifest)
    write_json(destination / "data_manifest.json", manifest)


def main() -> None:
    """Convert all five official published cohorts and write a local catalog."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    cohorts = {}
    for seed in PUBLISHED_SEEDS:
        destination = output / f"arrays_seed{seed}"
        manifest = destination / "data_manifest.json"
        if not destination.exists():
            with TemporaryDirectory(prefix=f"seed{seed}-", dir=output) as staging:
                directory = Path(staging)
                arrays = directory / "arrays"
                arrays.mkdir()
                read_archive_collection(
                    args.archive,
                    directory,
                    seed,
                    lambda collection: convert_collection(collection, arrays, seed),
                )
                arrays.rename(destination)
        cohorts[str(seed)] = {
            "data_dir": destination.name,
            "data_manifest": manifest.relative_to(output).as_posix(),
            "data_manifest_sha256": sha(manifest),
        }
    write_json(
        output / "catalog.json",
        {"schema_version": 1, "published_seeds": PUBLISHED_SEEDS, "cohorts": cohorts},
    )


if __name__ == "__main__":
    main()
