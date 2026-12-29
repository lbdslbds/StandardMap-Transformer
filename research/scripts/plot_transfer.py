"""Compare Standard Map score and speed rankings at the predeclared eight-second cap."""

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

from standard_map.report import read_rows

from .figures import GRAY, HERE, INK, TEAL, finish, heading, plt
from .observed_data import STATIONS
from .transfer_protocol import TARGETS

SPEED = "#b34e11"
NAMES = {
    "harper": "Kicked Harper",
    "cat": "Arnold cat map",
    "lorenz63": "Lorenz-63",
    "henon": "Hénon",
    "rossler": "Rössler",
    "mackey_glass": "Mackey–Glass",
    "temperature": "Daily high temperature",
    "discharge": "Daily river discharge",
    "tide": "Hourly water level",
}
FIELDS = (
    ("one_step_mse", "One-step MSE"),
    ("rollout_rmse", "50-step RMSE"),
    ("valid_steps", "Valid forecast length"),
)


def main():
    fig, panels = plt.subplots(1, 3, figsize=(14, 7.9), sharey=True)
    fig.subplots_adjust(top=0.73, bottom=0.14, left=0.192, right=0.972, wspace=0.17)
    heading(
        fig,
        "How well do Standard Map rankings transfer?",
        "Spearman rank correlation   /   9 neural architectures   /   "
        "target of 18,698 parameters   /   8 seconds per model on XPU",
    )
    handles = [
        Line2D(
            [], [], marker="o", linewidth=2.5, color=TEAL, label="Source score and 95% seed range"
        ),
        Line2D(
            [],
            [],
            marker="D",
            linestyle="",
            markeredgewidth=1.5,
            markerfacecolor="white",
            color=SPEED,
            label="Source training speed only",
        ),
    ]
    fig.legend(
        handles=handles,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.027, 0.879),
        frameon=False,
        labelcolor=INK,
        handlelength=2.7,
        fontsize=11,
    )
    positions = {
        **dict(zip(TARGETS, range(6), strict=True)),
        **dict(zip(STATIONS, range(7, 10), strict=True)),
    }
    panels[0].set_yticks(list(positions.values()), [NAMES[t] for t in positions])
    panels[0].set_ylim(9.62, -0.62)
    for ax, (field, title) in zip(panels, FIELDS, strict=True):
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12, color=INK)
        ax.set_xlim(-1.065, 1.065)
        ax.xaxis.set_major_locator(FixedLocator([-1, -0.5, 0, 0.5, 1]))
        ax.tick_params(length=0, labelsize=10.5, colors=INK, pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#dce3e6", linewidth=1)
        ax.axvline(0, color=GRAY, linewidth=1, linestyle=(0, (3, 3)))
        ax.axhspan(5.65, 6.35, color="white", zorder=2)
        ax.axhline(6, color="#bacbd4", zorder=3, linewidth=1)
        for prefix, tasks in (("compute_transfer", TARGETS), ("observed", STATIONS)):
            rows = read_rows(HERE / f"{prefix}_correlations.csv")
            subset = [
                r for r in rows if (r["metric"], r["models"], r["budget"]) == (field, "9", "8s")
            ]
            if sorted(r["task"] for r in subset) != sorted(tasks):
                raise ValueError(f"Incomplete eight-second {prefix} comparison for {field}")
            for r in subset:
                y = positions[r["task"]]
                low, high = float(r["seed_bootstrap_low"]), float(r["seed_bootstrap_high"])
                ax.plot([low, high], [y - 0.10] * 2, color=TEAL, lw=2.8, alpha=0.78)
                ax.plot(
                    float(r["spearman"]), y - 0.10, "o", color=TEAL, ms=8, mec="white", zorder=4
                )
                ax.plot(
                    float(r["speed_spearman"]),
                    y + 0.13,
                    "D",
                    color=SPEED,
                    mew=1.65,
                    mfc="white",
                    ms=5.5,
                    zorder=4,
                )
    panels[0].text(
        -0.55,
        6,
        "Observed series",
        transform=panels[0].get_yaxis_transform(),
        color=GRAY,
        va="center",
        fontsize=10,
        weight="bold",
    )
    finish(
        fig,
        "transfer",
        "Closer to +1 means closer rankings. Ranges resample training seeds "
        "within each task, keeping each station’s test history fixed.",
    )


if __name__ == "__main__":
    main()
