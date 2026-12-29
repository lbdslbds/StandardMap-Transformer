"""Torus maps and trajectory-level dataset splitting."""

import math

import numpy as np

SYSTEMS = {"standard": "Standard map", "harper": "Kicked Harper", "cat": "Arnold cat map"}


def simulate(initial: np.ndarray, k: float, steps: int, *, system: str = "standard") -> np.ndarray:
    """Advance one or more (I, theta) pairs, including the initial state at index 0."""
    initial = np.asarray(initial, dtype=np.float64)
    if initial.shape[-1:] != (2,) or steps < 0 or not math.isfinite(k):
        raise ValueError("Expected (..., 2) initial states, a finite K and nonnegative steps")
    if system not in SYSTEMS or (system == "cat" and k != 1):
        raise ValueError("Expected standard, harper or cat (fixed unit shear, K=1)")
    path = np.empty((*initial.shape[:-1], steps + 1, 2), dtype=np.float64)
    path[..., 0, :] = initial
    action, angle = initial[..., 0], initial[..., 1]
    for t in range(1, steps + 1):
        kick = angle if system == "cat" else k * np.sin(angle)
        action = (action + kick) % math.tau
        drift = -k * np.sin(action) if system == "harper" else action
        angle = (angle + drift) % math.tau
        path[..., t, 0] = action
        path[..., t, 1] = angle
    return path


def generate_standard_map_data(K, num_trajectories=2000, steps_per_traj=150, seed=None):
    """Return (trajectory, time, state) after the first through the last update."""
    return _sample(K, num_trajectories, steps_per_traj, seed, "standard")


def _sample(k, count, steps, seed, system):
    if count <= 0 or steps <= 0:
        raise ValueError("Number of trajectories and steps must be positive")
    rng = np.random.default_rng(seed)
    initial = rng.uniform(0, math.tau, (count, 2))
    return simulate(initial, k, steps, system=system)[:, 1:]


def make_splits(
    k: float,
    trajectories: int,
    test_trajectories: int,
    steps: int,
    seed: int,
    *,
    system: str = "standard",
    train_multiplier: int = 1,
):
    """Enlarge only the training prefix, holding validation and test trajectories fixed."""
    if trajectories < 2 or train_multiplier < 1:
        raise ValueError("Need at least two trajectories and a positive train multiplier")
    train_seed, test_seed, extra_seed = np.random.SeedSequence(seed).spawn(3)
    data = _sample(k, trajectories, steps, train_seed, system)
    test = _sample(k, test_trajectories, steps, test_seed, system)
    split = int(0.8 * trajectories)
    train = data[:split]
    if train_multiplier > 1:
        extra = _sample(k, split * (train_multiplier - 1), steps, extra_seed, system)
        train = np.concatenate((train, extra))
    return train, data[split:], test


def prepare_data(data: np.ndarray, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Materialize (history, next state) pairs in trajectory order for the legacy API."""
    data = np.asarray(data)
    if data.ndim != 3 or n_steps <= 0:
        raise ValueError("Expected (trajectory, time, features) and a positive history length")
    features = data.shape[-1]
    if data.shape[1] <= n_steps or not len(data):
        return np.empty((0, n_steps, features), data.dtype), np.empty((0, features), data.dtype)
    windows = np.lib.stride_tricks.sliding_window_view(data, n_steps + 1, axis=1)
    windows = windows.swapaxes(-1, -2).reshape(-1, n_steps + 1, features)
    return windows[:, :-1].copy(), windows[:, -1].copy()
