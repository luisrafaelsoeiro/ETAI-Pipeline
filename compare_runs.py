"""
Compares runs on the scoreboard with the corrected paired t-test (weeks 10-11).

Every run uses the same CV folds (`cv.random_state`), and the scoreboard keeps each run's
validation score per fold (`fold_1` .. `fold_k`), so two runs can be compared fold by fold
without copying numbers by hand:

    python compare_runs.py 20261128_101500 20261128_101530 20261128_101610
    python compare_runs.py --scoreboard results/adult/runs.csv <run> <run>

The first run is the reference: each other run is compared with it (other minus reference).
Only compare runs that differ in ONE setting, on the same data, target, metric and folds.
"""
import argparse
import sys

import pandas as pd

from src.evaluate import corrected_paired_test


def compare_runs(runs: pd.DataFrame, reference: str, others: list) -> pd.DataFrame:
    """One row per run in `others`: its mean score, the mean difference from `reference`, the folds
    it wins, t and the p-value of the corrected paired t-test (test/train ratio 1 / (k - 1))."""
    fold_columns = [c for c in runs.columns if c.startswith("fold_")]
    by_run = runs.assign(run=runs["run"].astype(str)).set_index("run")
    missing = [r for r in [reference, *others] if r not in by_run.index]
    if missing:
        raise ValueError(f"runs not on the scoreboard: {missing}")
    base = by_run.loc[reference, fold_columns].dropna().astype(float)
    k = len(base)
    rows = []
    for run in others:
        scores = by_run.loc[run, fold_columns].dropna().astype(float)
        if len(scores) != k:
            raise ValueError(f"run {run} has {len(scores)} folds, the reference {k}: not comparable")
        if by_run.loc[run, "metric"] != by_run.loc[reference, "metric"]:
            raise ValueError(f"run {run} is scored on {by_run.loc[run, 'metric']}, the reference on "
                             f"{by_run.loc[reference, 'metric']}")
        test = corrected_paired_test(scores.values, base.values, test_train_ratio=1 / (k - 1))
        label = {c: by_run.loc[run, c] for c in ("model", "imputer", "anomaly") if c in by_run.columns}
        rows.append({"run": run, **label, "mean": scores.mean(), "diff": test["mean_diff"],
                     "wins": test["wins"], "t": test["t"], "p": test["p_value"]})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Corrected paired t-test between runs on the scoreboard.")
    parser.add_argument("reference", help="run id of the reference run")
    parser.add_argument("others", nargs="+", help="run ids compared with the reference")
    parser.add_argument("--scoreboard", default="results/runs.csv", help="default: results/runs.csv")
    args = parser.parse_args(argv)
    try:
        runs = pd.read_csv(args.scoreboard, dtype={"run": str})
        table = compare_runs(runs, args.reference, args.others)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    reference = runs.assign(run=runs["run"].astype(str)).set_index("run").loc[args.reference]
    print(f"Reference: run {args.reference}, {reference['metric']} = {reference['mean']:.3f}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
