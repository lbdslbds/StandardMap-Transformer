"""Restart an experiment at a whole completed training, validating the randomized order."""

from standard_map.experiment import _write_csv
from standard_map.report import read_rows


def collect_jobs(path, expected, run):
    """Each item in expected describes all of one fit's snapshots, in order."""
    temporary = path.with_suffix(".partial")
    progress = path.with_suffix(".progress")
    source = path if path.exists() else progress
    rows = read_rows(source) if source.exists() else []
    start = 0
    for position, identity in enumerate(expected, 1):
        end = start + len(identity)
        if start == len(rows):
            if source == path:
                raise ValueError(f"Incomplete experiment at {path}")
            fresh = run(position)
            if len(fresh) != len(identity):
                raise ValueError(f"Missing snapshots for {path}, position {position}")
            rows.extend(fresh)
        else:
            fresh = None
        if end > len(rows) or any(
            str(r[key]) != str(value)
            for r, fields in zip(rows[start:end], identity, strict=True)
            for key, value in fields.items()
        ):
            raise ValueError(f"Unexpected settings or job order at {path}, position {position}")
        if fresh is not None:
            _write_csv(temporary, rows)
            temporary.replace(progress)
            if position % 10 == 0 or position == len(expected):
                print(f"{path.stem} | {position}/{len(expected)}", flush=True)
        start = end
    if len(rows) != start:
        raise ValueError(f"Extra records at {source}")
    if source == progress:
        progress.replace(path)
    return read_rows(path)
