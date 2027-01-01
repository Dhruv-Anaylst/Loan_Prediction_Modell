"""Is the lower error driven by a single fold?"""

from collections import defaultdict

from .figure import Bar, read, report

SOURCE = "reports/folds.csv"


def reductions(data):
    by_fold = defaultdict(dict)
    for r in data:
        if r["model"] in ("Four fields", "With history"):
            pair = by_fold[int(r["fold"])]
            if r["model"] in pair:
                raise ValueError("Duplicate model result")
            pair[r["model"]] = r
    if set(by_fold) != set(range(1, 6)):
        raise ValueError("Expected the five published folds")
    rows = []
    for k, pair in sorted(by_fold.items()):
        if len(pair) != 2:
            raise ValueError("Missing comparison")
        a, b = pair["Four fields"], pair["With history"]
        if (a["rows"], a["observed"]) != (b["rows"], b["observed"]):
            raise ValueError("Inconsistent fold summaries")
        gain = float(a["brier"]) - float(b["brier"])
        rows.append(Bar(f"Fold {k}", gain, f"{gain:.4f}", f"{a['rows']} labels"))
    return rows


def calculate():
    return reductions(read(SOURCE))


if __name__ == "__main__":
    report(
        "Is the lower error driven by a single fold?",
        "Historical labels  /  reduction in Brier error",
        calculate(),
    )
