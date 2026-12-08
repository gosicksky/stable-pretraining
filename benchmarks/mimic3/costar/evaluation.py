"""Model setup, validation, and counterfactual scoring for MIMIC-III."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .common import evaluation, loader, move, require
from .components import GitHubCOSTAR, OutcomeModel, loss_statistics, weighted_loss
from .data import iter_mimic_counterfactual_chunks, load_mimic_counterfactual_base

INPUT_KEYS = ("dynamic_history", "static_features", "valid_mask")
ARMS = ("random", "ssl")
STAGES = ("source", "target")
HORIZONS = 11
REPORT_HORIZONS = 6
SSL_BATCH_SIZE = 64
SUPERVISED_BATCH_SIZE = 32
VALIDATION_BATCH_SIZE = 128
COUNTERFACTUAL_CHUNK_SIZE = 1024
SSL_MAX_EPOCHS = 200
SUPERVISED_MAX_EPOCHS = 100
PATIENCE = 20

CONFIG = {
    "covariate_dim": 25,
    "treatment_dim": 3,
    "outcome_dim": 2,
    "static_dim": 44,
    "d_model": 36,
    "num_heads": 3,
    "num_layers": 1,
    "max_relative_distance": 15,
    "ffn_hidden_dim": 144,
    "predictor_hidden_dim": 72,
    "dropout": 0.1,
    "temperature": 1.0,
    "momentum": 0.99,
    "lr": 0.001,
    "weight_decay": 0.0,
    "scale_std": 0.5,
    "shift_std": 0.5,
    "jitter_std": 0.5,
    "augmentation_probability": 0.5,
}


def _counterfactual_metrics(sums: torch.Tensor, counts: torch.Tensor) -> dict[str, Any]:
    """Compute the per-horizon and reported RMSE values from squared errors.

    Args:
        sums: Squared-error totals with shape [11, 2], one column per outcome.
        counts: Valid prediction-origin counts for each of the 11 horizons.

    Returns:
        Metric values and error totals, including mean RMSE over horizons 1–6.
        Outcome errors are summed without dividing by the number of outcomes.
    """
    require(
        sums.shape == (HORIZONS, 2) and counts.shape == (HORIZONS,),
        "Metric schema changed.",
    )
    require(
        bool(torch.isfinite(sums).all())
        and bool((sums >= 0).all())
        and bool((counts > 0).all()),
        "Invalid error totals.",
    )
    rmse = (sums.double().sum(-1) / counts.double()).sqrt()
    return {
        "mean_rmse6": float(rmse[:REPORT_HORIZONS].mean()),
        "rmse_per_horizon": rmse.tolist(),
        "squared_error_sum_per_horizon_and_outcome": sums.tolist(),
        "target_count_per_horizon": counts.tolist(),
    }


def base_model() -> GitHubCOSTAR:
    """Construct the SSL model using the recorded benchmark configuration.

    Returns:
        A newly initialized GitHub-profile model with encoder and pooling.
    """
    return GitHubCOSTAR(CONFIG)


def outcome_model(
    encoder_state: dict[str, torch.Tensor] | None = None,
    head_state: dict[str, torch.Tensor] | None = None,
) -> OutcomeModel:
    """Build an outcome model from an encoder and optional prediction head.

    Args:
        encoder_state: Optional complete encoder state, loaded strictly.
        head_state: Optional complete head state; otherwise initialize a head.

    Returns:
        An outcome model with the benchmark pooling and additive decoder.
    """
    base = base_model()
    if encoder_state is not None:
        base.encoder.load_state_dict(encoder_state, strict=True)
    model = OutcomeModel(
        base.encoder,
        base.pooling,
        d_model=CONFIG["d_model"],
        treatment_dim=CONFIG["treatment_dim"],
        outcome_dim=CONFIG["outcome_dim"],
        max_horizon=HORIZONS,
        hidden_dim=128,
    )
    if head_state is not None:
        model.head.load_state_dict(head_state, strict=True)
    return model


def ssl_validation(
    model: nn.Module, dataset: Any, seed: int, device: str
) -> dict[str, float | int]:
    """Evaluate SSL loss with the reference EMA and augmentation behavior.

    Args:
        model: SSL model already on the requested device. Validation updates
            its teacher EMA and advances augmentation RNG streams.
        dataset: Source validation dataset yielding SSL history batches.
        seed: Published run seed used to initialize the validation loader.
        device: Device receiving each validation batch.

    Returns:
        The patient-weighted loss and the number of patients.
    """
    training_flags = [(child, child.training) for child in model.modules()]
    total, patients = 0.0, 0
    try:
        model.eval()
        with torch.no_grad():
            for batch in loader(dataset, VALIDATION_BATCH_SIZE, seed=6000 + seed):
                batch = move(batch, device)
                result = model(batch, stage="fit")
                count = len(batch["valid_mask"])
                value = float(result["loss"])
                require(math.isfinite(value), "Nonfinite SSL validation loss.")
                total += value * count
                patients += count
    finally:
        for child, training in training_flags:
            child.training = training
    return {"loss": total / patients, "patients": patients}


def factual_validation(
    model: OutcomeModel, dataset: Any, device: str
) -> dict[str, float | int]:
    """Evaluate factual outcomes using the recorded checkpoint selector.

    Args:
        model: Outcome model already on the requested device.
        dataset: Factual dataset with standardized targets and target masks.
        device: Device receiving each validation batch.

    Returns:
        The patient-weighted loss and the number of patients.
    """
    total, patients = 0.0, 0
    with evaluation(model):
        for batch in loader(dataset, VALIDATION_BATCH_SIZE, seed=7000):
            batch = move(batch, device)
            prediction = model(batch)
            value = float(
                weighted_loss(prediction, batch["target"], batch["target_mask"])
            )
            count = len(batch["valid_mask"])
            total += value * count
            patients += count
    return {"selection_loss": total / patients, "patients": patients}


def restore(path: Path, device: str) -> OutcomeModel:
    """Restore a complete selected model for counterfactual inference.

    Args:
        path: Path to the selected outcome-model checkpoint.
        device: Device on which to place the restored model.

    Returns:
        An evaluation-mode outcome model with its full encoder and head state.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = outcome_model()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval()


def counterfactual(model: OutcomeModel, device: str, seed: int) -> dict[str, Any]:
    """Evaluate counterfactual outcomes with separate mode-specific caches.

    Args:
        model: Selected outcome model already on the requested device.
        device: Device used for history encoding and outcome prediction.
        seed: Published cohort seed resolved through the configured catalog.

    Returns:
        Test RMSE and SSE/counts, using one-step cases for horizon 1 and
        sequential cases for horizons 2–11.
    """
    sums = torch.zeros(HORIZONS, 2, dtype=torch.float64)
    counts = torch.zeros(HORIZONS, dtype=torch.long)
    with evaluation(model):
        for mode in ("one_step", "sequential"):
            base = load_mimic_counterfactual_base(seed=seed, mode=mode)
            histories, masks = [], []
            for start in range(0, len(base["dynamic_history"]), VALIDATION_BATCH_SIZE):
                batch = move(
                    {
                        key: value[start : start + VALIDATION_BATCH_SIZE]
                        for key, value in base.items()
                        if key in INPUT_KEYS
                    },
                    device,
                )
                histories.append(model.encode_history(batch).cpu())
                masks.append(batch["valid_mask"].cpu())
            cached, valid = torch.cat(histories), torch.cat(masks)
            for chunk in iter_mimic_counterfactual_chunks(
                seed=seed, mode=mode, chunk_size=COUNTERFACTUAL_CHUNK_SIZE
            ):
                patients, origins = (
                    chunk["patient_index"].long(),
                    chunk["origin_index"].long(),
                )
                require(
                    bool(valid[patients, origins].all()),
                    "Invalid counterfactual origin.",
                )
                history = cached[patients, origins].unsqueeze(1).to(device)
                plans = chunk["future_treatments"].unsqueeze(1).to(device)
                target = chunk["target_standardized"].unsqueeze(1).to(device)
                mask = chunk["target_mask"].unsqueeze(1).to(device)
                prediction = model.predict_from_history(history, plans, mask)
                errors, available = loss_statistics(prediction, target, mask)
                chosen = slice(0, 1) if mode == "one_step" else slice(1, None)
                sums[chosen] += errors[chosen]
                counts[chosen] += available[chosen]
    return _counterfactual_metrics(sums, counts)
