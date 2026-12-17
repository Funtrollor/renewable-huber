"""Recompute the fixed-work diagnostic tables, not a release gate.

Uses only the Python 3.10+ standard library. No trimming or retries. A block
is the sampling unit, not each invocation inside it.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from statistics import median

DEFAULT = Path(__file__).resolve().parents[2] / "benchmarks/diagnostics/v100/variance-blocks.json"


def summarize(experiment: dict) -> dict:
    fields = experiment["fields"]
    if fields[:3] != ["round", "group", "ms"] or len(fields) != len(set(fields)):
        raise ValueError("expected round, group and ms followed by distinct control fields")
    blocks: dict[str, dict[int, dict]] = defaultdict(dict)
    for values in experiment["blocks"]:
        row = dict(zip(fields, values, strict=True))
        group, index = row["group"], row["round"]
        if index in blocks[group]:
            raise ValueError(f"duplicate block for {group} in round {index}")
        if row["ms"] <= 0 or not all(math.isfinite(row[key]) for key in fields[2:]):
            raise ValueError(f"invalid observation for {group} in round {index}")
        blocks[group][index] = row
    reference = "global" if "global" in blocks else "all"
    rounds = range(experiment["rounds"])
    if (
        reference not in blocks
        or set(blocks) != set(experiment["iterations_and_final_objective"])
        or len(rounds) < 2
        or any(set(data) != set(rounds) for data in blocks.values())
    ):
        raise ValueError("missing groups or incomplete rounds")
    result = {}
    for group, data in blocks.items():
        times = [data[i]["ms"] for i in rounds]
        center = median(times)
        ratios = [blocks[reference][i]["ms"] / data[i]["ms"] for i in rounds]
        correlations = {}
        for key in fields[3:]:
            control = [data[i][key] for i in rounds]
            if min(control) != max(control) and min(times) != max(times):
                correlations[key] = round(statistics.correlation(times, control), 3)
        result[group] = {
            "median_ms": round(center, 3),
            "relative_mad_percent": round(100 * median(abs(x / center - 1) for x in times), 3),
            "reference": reference,
            "paired_median_reference_over_group": round(median(ratios), 3),
            "faster_rounds": sum(ratio > 1 for ratio in ratios),
            "rounds": len(rounds),
            "pearson_r": correlations,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT)
    data = json.loads(parser.parse_args().path.read_text(encoding="utf-8"))
    if data["kind"] != "diagnostics_only" or data["schema_version"] != 1:
        raise ValueError("expected diagnostic schema 1")
    results = {name: summarize(value) for name, value in data["experiments"].items()}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
