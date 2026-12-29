"""Fixed design and common-seed rules for docs/compute-transfer-protocol.md."""

import random

from .observed_data import STATIONS
from .records import grouped

# All three source conditions use the same random draws.
# The values specify the system, K if applicable, start of the seed range and feature count.
CASES = {
    "standard_02": ("standard", 0.2, 1401, 4),
    "standard_15": ("standard", 1.5, 1401, 4),
    "standard_50": ("standard", 5.0, 1401, 4),
    "harper": ("harper", 1.5, 1501, 4),
    "cat": ("cat", 1.0, 1601, 4),
    "lorenz63": ("lorenz63", None, 1701, 3),
    "henon": ("henon", None, 1801, 2),
    "rossler": ("rossler", None, 1901, 3),
    "mackey_glass": ("mackey_glass", None, 2001, 1),
}
SOURCES = tuple(task for task, config in CASES.items() if config[0] == "standard")
TARGETS = tuple(task for task in CASES if task not in SOURCES)
REPEATS = 12
LIMITS = (4.0, 8.0)
EPOCHS = 16
PARAMETERS = 18698
BUDGETS = ("4s", "8s", "16ep")
METRICS = ("one_step_mse", "rollout_rmse", "valid_steps")


def schedule(tasks, models, repeats):
    tasks = tuple(tasks)
    if set(tasks).issubset(STATIONS):
        cases, base = STATIONS, 885013
    elif set(tasks).issubset(CASES):
        cases, base = CASES, 884013
    else:
        raise ValueError("Schedule simulated systems and recorded stations separately")
    for repeat in range(repeats):
        rng = random.Random(base + repeat)
        order = list(tasks)
        rng.shuffle(order)
        for position, task in enumerate(order, 1):
            seed = cases[task][2] + repeat
            jobs = list(models)
            rng.shuffle(jobs)
            yield task, seed, position, jobs


def common_seeds(attempts):
    """Pair the source across tasks and models, but do not mix unrelated test seeds."""
    complete = {}
    for (budget,), group in grouped(attempts, ("budget",)).items():
        source = set()
        for (task,), by_task in grouped(group, ("task",)).items():
            trials = grouped(by_task, ("model",))
            ready = set.intersection(
                *[{r["seed"] for r in batch if r["status"] == "ok"} for batch in trials.values()]
            )
            complete[task, budget] = ready
            if task in SOURCES:
                source.add(task)
        if source:
            shared = set.intersection(*(complete[s, budget] for s in source))
            for task in source:
                complete[task, budget] = shared
    return complete
