"""Report paired patient-cluster uncertainty for the observed INCART queues."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

CANDIDATE = ("Robust statistics + RR", "Minimum coverage + shared")
COMPARISONS = {
    "vs_rr_same_queue": ("RR only", "Minimum coverage + shared"),
    "vs_original_statistics_same_queue": ("Original statistics", "Minimum coverage + shared"),
    "vs_original_statistics_per_record": ("Original statistics", "Per-record"),
    "vs_candidate_per_record": ("Robust statistics + RR", "Per-record"),
    "vs_candidate_shared": ("Robust statistics + RR", "Shared"),
    "vs_candidate_l3_same_queue": ("Robust statistics + RR + L3", "Minimum coverage + shared"),
}


def patient_id(header):
    text = header.read_text(encoding="ascii")
    match = re.search(r"^#\s*patient\s+(\d+)\s*$", text, re.M | re.I)
    if match is None:
        raise ValueError(f"No patient group in {header}")
    return int(match[1])


def summarize(results, incart, replicates=2000):
    rows = pd.read_csv(results / "external_by_record.csv")
    rows = rows[rows.budget.eq(.10)]
    groups = {r: patient_id(incart / f"{r}.hea") for r in rows.record.unique()}
    assert len(groups) == 75 and len(set(groups.values())) == 32

    def counts(selection):
        model, queue = selection
        subset = rows[rows.model.eq(model) & rows.queue.eq(queue)].copy()
        subset["patient_group"] = subset.record.map(groups)
        return subset.groupby("patient_group")[["found", "reference_pvc"]].sum()

    candidate = counts(CANDIDATE)
    rng = np.random.default_rng(142)
    indices = rng.integers(len(candidate), size=(replicates, len(candidate)))
    denom = candidate.reference_pvc.to_numpy()
    boot_denom = denom[indices].sum(axis=1)
    results_map = {}
    for name, selection in COMPARISONS.items():
        baseline = counts(selection).reindex(candidate.index)
        np.testing.assert_array_equal(baseline.reference_pvc, denom)
        difference = candidate.found.to_numpy() - baseline.found.to_numpy()
        boot_difference = difference[indices].sum(axis=1)
        samples = boot_difference[boot_denom > 0] / boot_denom[boot_denom > 0]
        lo, hi = np.quantile(samples, [.025, .975])
        results_map[name] = dict(pvc_difference=int(difference.sum()),
                                 recall_difference=float(difference.sum() / denom.sum()),
                                 ci95_lower=float(lo), ci95_upper=float(hi))
    return dict(patient_groups=len(candidate), review_budget=.10, replicates=replicates,
                method="Paired patient bootstrap of already allocated queue outcomes",
                comparisons=results_map)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--incart", type=Path, required=True)
    args = parser.parse_args()
    results = summarize(args.results, args.incart)
    text = json.dumps(results, indent=2)
    (args.results / "paired_comparisons.json").write_text(text + "\n", encoding="utf-8")
    print(text)
