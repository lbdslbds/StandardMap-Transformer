"""Test-set metrics in radians. Both coordinates wrap because the simulator wraps both."""

import math

import numpy as np
import torch
from torch import Tensor, nn

from .training import WindowBatches


def circular_error(predicted: Tensor, actual: Tensor) -> Tensor:
    """Shortest signed displacement on each circle, including multiple full rotations."""
    return (predicted - actual + math.pi).remainder(math.tau) - math.pi


def finite_time_lyapunov(
    angles: np.ndarray,
    k: float,
    *,
    system: str = "standard",
    next_actions: np.ndarray | None = None,
) -> np.ndarray:
    """log largest singular value of the H-step tangent map, divided by H.

    Pair the angle BEFORE each kick with the action AFTER it for the Harper map.
    Renormalize the 2x2 products at every step to avoid overflow on long orbits.
    """
    angles = np.asarray(angles, dtype=np.float64)
    if angles.ndim != 2 or not angles.shape[1]:
        raise ValueError("Expected one or more pre-update angles per trajectory")
    if system == "harper" and np.shape(next_actions) != angles.shape:
        raise ValueError("Kicked Harper requires a post-kick action for each angle")
    if system not in ("standard", "cat", "harper") or (system == "cat" and k != 1):
        raise ValueError("Expected standard, harper or cat (fixed unit shear, K=1)")
    product = np.broadcast_to(np.eye(2), (len(angles), 2, 2))
    log_scale = np.zeros(len(angles))
    for t, theta in enumerate(angles.T):
        # J = [[1, a], [b, 1 + ab]] for successive kick and drift derivatives a, b.
        a = 1.0 if system == "cat" else (k * np.cos(theta))[:, None]
        b = -k * np.cos(next_actions[:, t, None]) if system == "harper" else 1.0
        first = product[:, 0] + a * product[:, 1]
        product = np.stack((first, product[:, 1] + b * first), axis=1)
        scale = np.linalg.norm(product, axis=(1, 2))
        product /= scale[:, None, None]
        log_scale += np.log(scale)
    largest = np.linalg.svd(product, compute_uv=False)[:, 0]
    return (log_scale + np.log(largest)) / angles.shape[1]


def valid_prefix(squared_errors: Tensor, threshold: float) -> Tensor:
    """Count initial consecutive steps with coordinate RMS error <= threshold radians."""
    acceptable = squared_errors.mean(dim=-1) <= threshold**2
    return acceptable.cumprod(dim=1).sum(dim=1)


@torch.inference_mode()
def rollout(model: nn.Module, initial: Tensor, horizon: int) -> Tensor:
    """Forecast in parallel, using only each trajectory's own prefix and past predictions."""
    if initial.ndim != 3 or not initial.size(1) or horizon < 0:
        raise ValueError("Expected (batch, history, features) and a nonnegative horizon")
    model.eval()
    count, window, features = initial.shape
    states = initial.new_empty(count, window + horizon, features)
    states[:, :window] = initial
    for step in range(horizon):
        states[:, window + step] = model(states[:, step : step + window])
    return states[:, window:]


def predict_future_trajectory(model, initial_sequence, steps_to_predict, device, n_steps_input):
    """Single-trajectory interface for callers of the original training script."""
    if not 0 < n_steps_input <= len(initial_sequence):
        raise ValueError("Initial sequence must cover the entire input window")
    prefix = torch.as_tensor(initial_sequence[-n_steps_input:], dtype=torch.float32, device=device)
    return rollout(model, prefix.unsqueeze(0), steps_to_predict)[0].cpu().numpy()


def mean_pearson(predicted: Tensor, actual: Tensor) -> list[float | None]:
    """Legacy linear correlation on raw coordinates. Exclude constant trajectories."""
    x = predicted.double() - predicted.double().mean(dim=1, keepdim=True)
    y = actual.double() - actual.double().mean(dim=1, keepdim=True)
    scale = x.norm(dim=1) * y.norm(dim=1)
    numerator = (x * y).sum(dim=1)
    result = []
    for num, den in zip(numerator.T, scale.T, strict=True):
        valid = den > 0
        result.append((num[valid] / den[valid]).mean().item() if valid.any() else None)
    return result


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    test: Tensor,
    window: int,
    horizon: int,
    batch_size: int,
    device: torch.device,
    threshold: float = 0.3,
) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    """Score all true-history windows, then one open-loop forecast per test trajectory."""
    if not 1 <= horizon <= test.size(1) - window:
        raise ValueError("Forecast horizon must fit within each test trajectory after its prefix")

    model.eval()
    squared = torch.zeros(2, device=device)
    raw_squared = torch.zeros((), device=device)
    count = 0
    for history, target in WindowBatches(test, window, batch_size):
        output = model(history.to(device))
        target = target.to(device)
        squared += circular_error(output, target).square().sum(dim=0)
        raw_squared += (output - target).square().sum()
        count += len(target)
    mse = squared.cpu() / count
    predictions = torch.cat(
        [
            rollout(model, prefix.to(device), horizon).cpu()
            for prefix in test[:, :window].split(batch_size)
        ]
    )
    truth = test[:, window : window + horizon].cpu()
    errors = circular_error(predictions, truth).square()
    if not (torch.isfinite(mse).all() and torch.isfinite(errors).all()):
        raise FloatingPointError("Non-finite prediction in test data")
    rmse_i, rmse_theta = errors.mean(dim=(0, 1)).sqrt().tolist()
    corr_i, corr_theta = mean_pearson(predictions, truth)
    valid = valid_prefix(errors, threshold)
    metrics = {
        "one_step_mse": mse.mean().item(),
        "one_step_raw_mse": raw_squared.item() / (2 * count),
        "one_step_rmse_i": mse[0].sqrt().item(),
        "one_step_rmse_theta": mse[1].sqrt().item(),
        "rollout_rmse": errors.mean().sqrt().item(),
        "rollout_rmse_i": rmse_i,
        "rollout_rmse_theta": rmse_theta,
        "valid_steps": valid.float().mean().item(),
        "valid_through_horizon": (valid == horizon).float().mean().item(),
        "pearson_i": corr_i,
        "pearson_theta": corr_theta,
    }
    per_step_rmse = errors.mean(dim=(0, 2)).sqrt().numpy()
    per_trajectory = {
        "rmse": errors.mean(dim=(1, 2)).sqrt().tolist(),
        "valid_steps": valid.tolist(),
    }
    return metrics, per_step_rmse, predictions[0].numpy(), per_trajectory
