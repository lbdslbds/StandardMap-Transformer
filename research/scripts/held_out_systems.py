"""Three held-out systems. The data and selection protocol are in docs/validation-protocol.md."""

import numpy as np

from .run_lorenz import rk4

SEEDS = {
    "henon": tuple(range(1001, 1017)),
    "rossler": tuple(range(1101, 1117)),
    "mackey_glass": tuple(range(1201, 1217)),
}
BOUNDS = {
    "henon": ([-0.05, -0.05], [0.05, 0.05]),
    "rossler": ([-3, -3, 0.1], [3, 3, 2]),
    "mackey_glass": ([0.6], [1.4]),
}
BURN = {"henon": 500, "rossler": 10000, "mackey_glass": 5000}


def henon_step(state):
    x, y = np.moveaxis(state, -1, 0)
    return np.stack((1 - 1.4 * x**2 + y, 0.3 * x), axis=-1)


def rossler_rhs(state):
    x, y, z = np.moveaxis(state, -1, 0)
    return np.stack((-y - z, x + 0.2 * y, 0.2 + z * (x - 5.7)), axis=-1)


def rossler_step(state):
    return rk4(state, dt=0.01, field=rossler_rhs)


def delayed(initial, steps, burn, stride=20, dt=0.1):
    """Heun's method with constant prehistory and the exact lag on both stages."""
    delay = round(17 / dt)
    if delay < 1 or not np.isclose(dt * delay, 17):
        raise ValueError("The grid must include the 17-unit delay")

    def velocity(x, lag):
        return 0.2 * lag / (1 + lag**10) - 0.1 * x

    # For the step from t to t+h, the ring begins at t-17 and ends at t.
    ring = np.repeat(initial[None, ...], delay + 1, axis=0)
    state = initial.copy()
    samples = []
    for index in range(burn + steps * stride):
        first = index % len(ring)
        a = velocity(state, ring[first])
        b = velocity(state + dt * a, ring[(first + 1) % len(ring)])
        state = state + 0.5 * dt * (a + b)
        ring[first] = state
        if index >= burn and (index + 1 - burn) % stride == 0:
            samples.append(state)
    return np.stack(samples, axis=1)


def simulate(system, initial, steps=96, burn=None):
    burn = BURN[system] if burn is None else burn
    if steps < 1 or burn < 0:
        raise ValueError("Invalid trajectory or burn-in length")
    if system == "mackey_glass":
        return delayed(initial, steps, burn)
    stride, step = {"henon": (1, henon_step), "rossler": (25, rossler_step)}[system]
    state = initial
    for _ in range(burn):
        state = step(state)
    points = []
    for _ in range(steps):
        for _ in range(stride):
            state = step(state)
        points.append(state)
    return np.stack(points, axis=1)


def data(system, seed, train=153, validation=39, test=128, steps=96, burn=None):
    bounds = BOUNDS[system]
    initial = [
        np.random.default_rng(stream).uniform(*bounds, size=(n, len(bounds[0])))
        for stream, n in zip(
            np.random.SeedSequence(seed).spawn(3), (train, validation, test), strict=True
        )
    ]
    with np.errstate(invalid="raise", over="raise", divide="raise"):
        trajectories = simulate(system, np.concatenate(initial), steps, burn)
        mean = trajectories[:train].mean(axis=(0, 1))
        std = trajectories[:train].std(axis=(0, 1))
        normalized = (trajectories - mean) / std
    if not np.isfinite(normalized).all():
        raise FloatingPointError(f"Invalid trajectories for {system} seed {seed}")
    return (*np.split(normalized, [train, train + validation]), mean, std)
