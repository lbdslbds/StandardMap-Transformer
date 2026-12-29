"""Headless experiment figures. Import pyplot only when plots are requested."""

import math

import numpy as np

from .data import SYSTEMS

LABELS = {
    "persistence": "Persistence",
    "drift": "Free rotor",
    "linear": "Linear",
    "mlp": "MLP",
    "gru": "GRU",
    "lstm": "LSTM",
    "ltc": "LTC",
    "cfc": "CfC",
    "mingru": "minGRU",
    "ssm": "Selective SSM",
    "kan": "RBF-KAN",
    "transformer": "Transformer",
}
COLORS = dict(
    zip(
        LABELS,
        (
            "#717a8a",
            "#9b6b3c",
            "#8c62ae",
            "#ce542d",
            "#14897a",
            "#c33d79",
            "#2485a3",
            "#6e40b2",
            "#698031",
            "#a53134",
            "#de9011",
            "#225fba",
        ),
        strict=True,
    )
)


def _comparison(plt, args, summary, curves):
    fig, axes = plt.subplot_mosaic(
        [["single", "multi"], ["steps", "steps"]],
        figsize=(14, max(8, 5 + 0.42 * len(summary))),
        layout="constrained",
    )
    fig.suptitle(
        f"{SYSTEMS[args.system]}   /   K = {args.k:g}    •    {args.test_trajectories} test trajectories per seed"
        f"    •    {len(args.seeds)} {'seeds' if len(args.seeds) > 1 else 'seed'}    •    {args.observation} input",
        fontsize=15,
        weight="bold",
    )
    # Identical ordering in both panels makes rank reversals visible.
    ordered = sorted(summary, key=lambda row: row["rollout_rmse_mean"])
    names = [row["model"] for row in ordered]
    for panel, key, title, unit in (
        ("single", "one_step_mse", "One-step MSE", "rad²"),
        ("multi", "rollout_rmse", f"RMSE over {args.horizon} predicted steps", "rad"),
    ):
        ax = axes[panel]
        values = np.array([row[key + "_mean"] for row in ordered])
        if values.min() > 0 and values.max() / values.min() > 30:
            ax.set_xscale("log")
        else:
            ax.set_xlim(0, max(1e-8, values.max() * 1.07))
        ax.set_yticks(range(len(names)), [LABELS[name] for name in names])
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.grid(axis="x", alpha=0.23)
        for index, (name, value) in enumerate(zip(names, values, strict=True)):
            ax.scatter(value, index, color=COLORS[name], s=65, zorder=3, clip_on=False)
            ax.text(1.04, index, f"{value:.4g}", va="center", transform=ax.get_yaxis_transform())
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel(f"{unit}   /   lower is better")

    ax = axes["steps"]
    for name in names:
        values = np.array([row["rmse"] for row in curves if row["model"] == name])
        mean = values.reshape(len(args.seeds), args.horizon).mean(axis=0)
        ax.plot(
            range(1, args.horizon + 1),
            mean,
            color=COLORS[name],
            label=LABELS[name],
            linestyle="--" if name in ("persistence", "drift") else "-",
            marker="o" if args.horizon == 1 else None,
            linewidth=2,
        )
    ax.set_title("Open-loop error at each forecast step", loc="left", weight="bold")
    ax.set(xlabel="Forecast step", ylabel="RMSE (rad)", ylim=(0, None))
    ax.grid(alpha=0.2)
    ax.legend(
        ncols=min(len(names), 6), loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False
    )
    return fig


def _example(plt, args, sample):
    count = len(args.models)
    fig, axes = plt.subplots(
        count, 3, squeeze=False, figsize=(13, max(3.6, 2.05 * count + 1)), layout="constrained"
    )
    truth = sample["truth"]
    future = np.arange(args.window, len(truth))
    for name, row in zip(args.models, axes, strict=True):
        pred = sample[name]
        row[0].scatter(
            truth[args.window :, 1],
            truth[args.window :, 0],
            s=11,
            color="#182333",
            label="True future",
        )
        row[0].scatter(
            pred[:, 1], pred[:, 0], s=19, marker="x", color=COLORS[name], label="Prediction"
        )
        row[0].set(xlim=(0, math.tau), ylabel=LABELS[name])
        for feature, ax in enumerate(row[1:]):
            if args.observation == "full" or feature == 1:
                start = args.window - 1.5 if args.observation == "last-angle" else -0.5
                ax.axvspan(start, args.window - 0.5, color="#e5ebf2")
            ax.plot(truth[:, feature], color="#182333", lw=1.25, marker=".", markersize=3)
            ax.plot(future, pred[:, feature], color=COLORS[name], lw=1.3, marker=".", ls="--")
        for ax in row:
            ax.set_ylim(-0.12, math.tau + 0.12)
            ax.grid(alpha=0.17)
    for ax, title in zip(
        axes[0], ("Phase space (θ, I)", "Action I (rad)", "Angle θ (rad)"), strict=True
    ):
        ax.set_title(title, weight="bold")
    axes[-1, 0].set_xlabel("θ (rad)")
    for ax in axes[-1, 1:]:
        ax.set_xlabel("Time step")
    fig.suptitle(
        f"{SYSTEMS[args.system]}   /   Test trajectory 1   /   K = {args.k:g}   /   seed {args.seeds[0]}\n"
        "Black = truth     •     Color = forecast     •     Shading = observed history",
        fontsize=13,
    )
    return fig


def _learning(plt, args, history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, key, title in zip(
        axes, ("train_loss", "val_loss"), ("Training", "Validation"), strict=True
    ):
        for name in args.models:
            values = np.array([row[key] for row in history if row["model"] == name])
            if values.size:
                mean = values.reshape(len(args.seeds), args.epochs).mean(axis=0)
                ax.plot(
                    range(1, args.epochs + 1),
                    mean,
                    label=LABELS[name],
                    color=COLORS[name],
                    marker=".",
                    lw=1.6,
                )
        ax.set(title=title, xlabel="Epoch", ylabel="MSE on sine / cosine features", yscale="log")
        ax.grid(alpha=0.2)
    axes[1].legend(frameon=False)
    return fig


def _training(plt, args, paths):
    """Show the first training trajectories only. Holdout data stays out of this plot."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    fig.suptitle(
        f"{SYSTEMS[args.system]}   /   Training sample   /   K = {args.k:g}   /   seed {args.seeds[0]}\n"
        f"First {len(paths)} trajectories, {paths.shape[1]} states each",
        fontsize=14,
        weight="bold",
    )
    axes[0].scatter(paths[..., 1], paths[..., 0], s=2, alpha=0.3, color="#2560a7")
    axes[0].set(
        xlim=(0, math.tau), xlabel="Angle θ (rad)", ylabel="Action I (rad)", title="Phase space"
    )
    for index, label in enumerate(("Action I", "Angle θ")):
        ax = axes[index + 1]
        for i, path in enumerate(paths[:3]):
            ax.plot(path[:, index], lw=1, alpha=0.8, label=f"Path {i + 1}")
        ax.set(xlabel="Time step", ylabel="Radians", title=label)
    for ax in axes:
        ax.set_ylim(-0.05, math.tau + 0.05)
        ax.grid(alpha=0.2)
    axes[-1].legend(
        frameon=False, ncols=min(len(paths), 3), loc="upper center", bbox_to_anchor=(0.5, -0.17)
    )
    return fig


def plot_results(args, summary, history, curves, sample):
    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = {
        "comparison": _comparison(plt, args, summary, curves),
        "forecast": _example(plt, args, sample),
    }
    if history:
        figures["learning"] = _learning(plt, args, history)
    if "training" in sample:
        figures["data"] = _training(plt, args, sample["training"])
    for name, fig in figures.items():
        fig.savefig(args.output_dir / f"{name}.png", dpi=150)
    if args.show:
        plt.show()
    for fig in figures.values():
        plt.close(fig)
