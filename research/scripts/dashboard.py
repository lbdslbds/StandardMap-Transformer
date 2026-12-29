"""Build the offline study explorer from the compact public CSVs, without training."""

import json
from pathlib import Path

from standard_map.plots import LABELS
from standard_map.report import read_rows

TABLES = (
    "difficulty",
    "difficulty_ftle",
    "long_errors",
    "long_survival",
    "profiles",
    "rollout_cost",
    "rollout_quality",
    "deployment",
    "deployment_plans",
    "deployment_latency",
    "timed",
    "timed_pairwise",
    "repeat_profiles",
    "repeat_timed",
    "repeat_timed_pairwise",
    "scaling",
    "scale_long",
    "selected",
    "capped",
    "search",
    "time_selected",
    "preferences",
    "preference_paired",
    "timed_search",
    "timed_search_paired",
    "timed_search_pairwise",
    "transfer",
    "transfer_ranks",
    "prospective_transfer",
    "prospective_transfer_ranks",
    "transfer_paths",
    "compute_transfer",
    "compute_transfer_correlations",
    "compute_transfer_ranks",
    "compute_transfer_test",
    "transfer_sensitivity",
    "observed",
    "observed_source",
    "observed_controls",
    "observed_policies",
    "observed_test",
    "observed_correlations",
    "observed_ranks",
    "prospective_policies",
    "prospective_models",
    "prospective_paired",
)


def number_or_text(value):
    if not value:
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        number = float(value)
    except ValueError:
        return value
    # The free-rotor control reaches near machine precision at K=0.
    return int(number) if number.is_integer() else number


def static_summary(data):
    """Keep the primary outcomes and source links readable with scripting disabled."""
    lines = []
    for key, name in (("compute_transfer", "六个模拟系统"), ("observed", "三个真实测站")):
        (test,) = data[key + "_test"]
        if test["status"] == "ok":
            values = (
                f"<td>{test['mean_spearman']:.3f}</td>"
                f"<td>{test['speed_mean_spearman']:.3f}</td>"
                f"<td>{test['p_two_sided']:.5f}</td>"
            )
        else:
            values = '<td colspan="3">配对种子不足</td>'
        lines.append(f'<tr><th scope="row"><a href="{key}_test.csv">{name}</a></th>{values}</tr>')
    return "".join(lines)


def render(folder):
    data = {"labels": LABELS}
    for table in TABLES:
        data[table] = [
            {key: number_or_text(value) for key, value in row.items()}
            for row in read_rows(folder / f"{table}.csv")
        ]
        if not data[table]:
            raise ValueError(f"Empty input: {table}")
    template = Path(__file__).with_name("study.html").read_text(encoding="utf-8")
    source = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return template.replace("__PRIMARY__", static_summary(data)).replace(
        "__DATA__", source.replace("<", r"\u003c")
    )


def build(folder):
    (folder / "study.html").write_text(render(folder), encoding="utf-8")


if __name__ == "__main__":
    build(Path("docs/results"))
