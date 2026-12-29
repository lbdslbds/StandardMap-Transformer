"""Prepare chronological, gap-free blocks from public NOAA and USGS station data."""

import argparse
import calendar
import csv
import hashlib
import math
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean, pstdev
from urllib.request import urlopen

DATA = Path("data/observed")
SIZE = 96
SPLITS = {"train": 153, "validation": 39, "test": 128}
SEGMENTS = sum(SPLITS.values())
ENDS = {"temperature": "2025-01-01", "discharge": "2025-01-01", "tide": "2024-01-01"}
STATION = "USW00094728"
STATIONS = {
    "temperature": ("temperature", None, 2101, 1),
    "discharge": ("discharge", None, 2201, 1),
    "tide": ("tide", None, 2301, 1),
}
TIDE_YEARS = range(2020, 2024)
FLOW_YEARS = range(1900, 2025, 25)
URLS = {
    STATION + ".dly": f"https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/{STATION}.dly",
    **{
        f"delaware-{y}.csv": (
            "https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/items?"
            "monitoring_location_id=USGS-01463500&parameter_code=00060&statistic_id=00003"
            f"&time={y}-01-01/{y + 24}-12-31&f=csv&limit=10000"
        )
        for y in FLOW_YEARS
    },
    **{
        f"9414290-{y}.csv": (
            "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?"
            f"product=hourly_height&begin_date={y}0101&end_date={y}1231"
            "&datum=MSL&station=9414290&time_zone=gmt&units=metric&format=csv"
        )
        for y in TIDE_YEARS
    },
}


def station_files(root):
    """Fetch only the specified numeric archives. Do not replace an existing snapshot."""
    root.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        out = root / name
        if out.exists():
            continue
        print("Downloading", name, flush=True)
        with urlopen(url, timeout=90) as response:
            body = response.read()
        if len(body) < 1000 or body.lstrip().startswith((b"<", b"{")):
            raise ValueError(f"Unexpected API response from {url}")
        with out.open("xb") as stream:
            stream.write(body)


def read_temperature(root):
    with (root / (STATION + ".dly")).open(encoding="ascii") as stream:
        for line in stream:
            if not line.startswith(STATION):
                raise ValueError("Incorrect GHCN station")
            year, month = int(line[11:15]), int(line[15:17])
            if line[17:21] != "TMAX" or not 1925 <= year <= 2024:
                continue
            for i in range(calendar.monthrange(year, month)[1]):
                field = line[21 + 8 * i : 29 + 8 * i]
                value = int(field[:5])
                if value != -9999 and field[6] == " ":
                    yield datetime(year, month, i + 1), value / 10


def read_discharge(root):
    expected = ("USGS-01463500", "00060", "00003", "ft^3/s")
    keys = ("monitoring_location_id", "parameter_code", "statistic_id", "unit_of_measure")
    for year in FLOW_YEARS:
        with (root / f"delaware-{year}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows or len(rows) >= 10000:
            raise ValueError("Empty or possibly truncated USGS response")
        for row in rows:
            date = datetime.fromisoformat(row["time"])
            if tuple(row[k] for k in keys) != expected or not year <= date.year <= year + 24:
                raise ValueError(f"Unexpected river record at {date}")
            if (
                row["approval_status"] == "Approved"
                and not row["qualifier"].strip()
                and row["value"]
            ):
                yield date, float(row["value"])


def read_tide(root):
    for year in TIDE_YEARS:
        with (root / f"9414290-{year}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream)
            if [v.strip() for v in next(rows)] != ["Date Time", "Water Level", "Sigma", "I", "L"]:
                raise ValueError("Unexpected NOAA water level columns")
            for stamp, level, _, inferred, limit in rows:
                time = datetime.fromisoformat(stamp)
                if time.year != year or time.minute or time.second:
                    raise ValueError("Expected hourly water levels")
                if level.strip() and inferred.strip() == limit.strip() == "0":
                    yield time, float(level)


def interval(task):
    return timedelta(hours=1) if task == "tide" else timedelta(days=1)


def select_blocks(pairs, cutoff, step, size=SIZE, count=SEGMENTS):
    """Work backwards on a fixed grid, dropping entire segments across missing readings."""
    values = {}
    for stamp, x in pairs:
        if stamp in values or not math.isfinite(x):
            raise ValueError(f"Duplicate or nonfinite observation at {stamp}")
        values[stamp] = x
    first = min(values)
    start = cutoff
    kept = []
    while start - size * step >= first and len(kept) < count:
        start -= size * step
        try:
            block = [values[start + i * step] for i in range(size)]
        except KeyError:
            continue
        kept.append((start, block))
    if len(kept) != count:
        raise ValueError(f"Only {len(kept)} complete segments, need {count}")
    return kept[::-1]


def split_names():
    return [k for k, n in SPLITS.items() for _ in range(n)]


def metadata(task, root=DATA):
    """Validate chronology, shape and contents before returning training-only scales."""
    path = root / (task + ".csv")
    step = interval(task)
    end = datetime.fromisoformat(ENDS[task])
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != ["split", "start", *(f"v{i + 1:02d}" for i in range(SIZE))]:
            raise ValueError("Unexpected station columns")
        raw = list(reader)
    parts = {s: [] for s in SPLITS}
    spans = {}
    prior = None
    for expected, (label, text, *values) in zip(split_names(), raw, strict=True):
        start = datetime.fromisoformat(text)
        if start + SIZE * step > end or (end - start) % (SIZE * step) or (prior and start < prior):
            raise ValueError(f"Misaligned or overlapping block at {start}")
        prior = start + SIZE * step
        if (
            label != expected
            or len(values) != SIZE
            or not all(math.isfinite(float(v)) for v in values)
        ):
            raise ValueError(f"Invalid observation block {label} {text}")
        parts[label].append(list(map(float, values)))
        spans.setdefault(label + "_start", text)
        spans[label + "_end"] = (prior - step).isoformat(timespec="minutes")
    training = [x for block in parts["train"] for x in block]
    avg, scale = fmean(training), pstdev(training)
    if not scale > 0:
        raise ValueError("Constant training data")
    first = datetime.fromisoformat(spans["train_start"])
    info = {
        "task": task,
        "interval_hours": int(step / timedelta(hours=1)),
        **SPLITS,
        **spans,
        "rejected_blocks": (end - first) // (SIZE * step) - len(raw),
        "train_mean": avg,
        "train_std": scale,
        "sha256_lf": hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest(),
    }
    return parts, info


def load(task, root=DATA):
    parts, info = metadata(task, root)
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as f:
        (expected,) = [r for r in csv.DictReader(f) if r["task"] == task]
    for key, value in info.items():
        if isinstance(value, float):
            same = math.isclose(value, float(expected[key]), rel_tol=1e-12)
        else:
            same = str(value) == expected[key]
        if not same:
            raise ValueError(f"Station manifest mismatch at {task} / {key}")
    return parts, info


def fingerprints():
    return {task: load(task)[1]["sha256_lf"] for task in STATIONS}


def standardized(task):
    """The same nonoverlapping chronological split is used at every initialization."""
    parts, info = load(task)
    center, scale = info["train_mean"], info["train_std"]
    return tuple(
        [[[(v - center) / scale] for v in sequence] for sequence in parts[label]]
        for label in SPLITS
    )


def build(source, output):
    output.mkdir(parents=True, exist_ok=False)
    info = []
    readers = {"temperature": read_temperature, "discharge": read_discharge, "tide": read_tide}
    for task, reader in readers.items():
        blocks = select_blocks(reader(source), datetime.fromisoformat(ENDS[task]), interval(task))
        with (output / (task + ".csv")).open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["split", "start", *(f"v{i + 1:02d}" for i in range(SIZE))])
            for label, (stamp, values) in zip(split_names(), blocks, strict=True):
                writer.writerow(
                    [
                        label,
                        stamp.isoformat(timespec="minutes"),
                        *(format(v, ".12g") for v in values),
                    ]
                )
        info.append(metadata(task, output)[1])
    with (output / "manifest.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(info[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(info)
    for task in readers:
        print(load(task, output)[1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/observed-source"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/observed-rebuilt"))
    parser.add_argument("--download", action="store_true", help="Fetch missing raw archives")
    args = parser.parse_args(argv)
    if args.download:
        station_files(args.source)
    build(args.source, args.output_dir)


if __name__ == "__main__":
    main()
