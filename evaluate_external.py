"""Frozen external INCART evaluation for CardioSignature Review."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import sosfiltfilt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
import wfdb
from wfdb.processing import xqrs_detect

from cardiosignature import features, load_mitdb, partition
from development import FILTER, NOISE, augment_design, linear, mix_artifact, rr_features

FRACTIONS = (.05, .10, .20)
MODEL_NAMES = ("RR only", "Original statistics", "Robust statistics + RR", "Robust statistics + RR + L3")
QUEUES = ("Per-record", "Shared", "Minimum coverage + shared")


def beat_windows(signal, detections, fs):
    left, right = round(.25 * fs), round(.45 * fs)
    eligible = (detections >= left) & (detections + right <= len(signal))
    samples = detections[eligible]
    offsets = np.linspace(-left, right - 1, 64)
    low = np.floor(offsets).astype(int)
    values = signal[samples[:, None] + low]
    high = signal[samples[:, None] + np.minimum(low + 1, right - 1)]
    waves = values + (high - values) * (offsets - low)
    rhythm = np.empty((len(samples), 6))
    if len(detections) >= 2:
        rr = np.diff(detections) / fs
        typical = pd.Series(rr).rolling(15, min_periods=1).median().to_numpy()
        i = np.flatnonzero(eligible)
        previous = rr[np.maximum(i - 1, 0)]
        following = rr[np.minimum(i, len(rr) - 1)]
        reference = typical[np.maximum(i - 1, 0)]
        rhythm = np.column_stack((previous, following, previous / reference, following / reference,
                                  previous / following, (i > 0) & (i < len(detections) - 1)))
    else:
        rhythm[:] = [1., 1., 1., 1., 1., 0.]
    return samples, waves, rhythm


def align(samples, reference, tolerance):
    """One-to-one greedy minimum absolute distance within the fixed tolerance."""
    candidates = []
    for i, sample in enumerate(samples):
        first, last = reference.searchsorted([sample - tolerance, sample + tolerance], side="left")
        if last < len(reference) and reference[last] == sample + tolerance:
            last += 1
        candidates.extend((abs(int(sample - reference[j])), i, j) for j in range(first, last))
    matched = np.full(len(samples), -1, dtype=int)
    used = set()
    for _, i, j in sorted(candidates):
        if matched[i] == -1 and j not in used:
            matched[i] = j
            used.add(j)
    return matched


def read_record(base):
    rec = wfdb.rdrecord(str(base), channel_names=["II"])
    if rec.sig_name != ["II"]:
        raise ValueError(f"Lead II unavailable in {base.name}")
    signal = rec.p_signal[:, 0]
    if rec.units[0].lower() != "mv" or not np.isfinite(signal).all():
        raise ValueError(f"Invalid signal in {base.name}")
    ann = wfdb.rdann(str(base), "atr")
    is_beat = np.isin(ann.symbol, list("NLRBAaJSVrFejnE/fQ?"))
    reference = ann.sample[is_beat]
    symbols = np.asarray(ann.symbol)[is_beat]
    qrs = xqrs_detect(signal, rec.fs, verbose=False)
    samples, waves, rhythm = beat_windows(signal, qrs, rec.fs)
    matched = align(samples, reference, round(.10 * rec.fs))
    target = np.zeros(len(samples), dtype=bool)
    accepted = matched >= 0
    target[accepted] = symbols[matched[accepted]] == "V"
    frame = pd.DataFrame({"record": base.name, "sample": samples, "seconds": samples / rec.fs,
                          "target": target, "matched": accepted})
    audit = dict(record=base.name, fs=rec.fs, reference_beats=len(reference),
                 reference_pvc=int((symbols == "V").sum()), eligible_detections=len(samples),
                 matched_detections=int(accepted.sum()), matched_pvc=int(target.sum()))
    return frame, waves, rhythm, audit


def train_models(ecg, noise):
    waves, labels, groups, records, centers, _ = load_mitdb(ecg)
    rhythm = rr_features(records, centers, ecg)
    train, _, _ = partition(groups, labels)
    baseline = linear().fit(features(waves[train])["statistics"], labels[train])
    rr_only = linear().fit(rhythm[train], labels[train])
    raw = [waves[train]]
    rng = np.random.default_rng(38)
    for kind in NOISE:
        artifact = wfdb.rdrecord(str(noise / kind)).p_signal[:, 0]
        source = artifact[:len(artifact) * 2 // 3 - 360]
        for snr in (6, 0):
            raw.append(mix_artifact(waves[train], source, snr, rng))
    augmented = augment_design(np.vstack(raw), np.tile(rhythm[train], (len(raw), 1)), True, features)
    models = [rr_only, baseline]
    for matrix in augmented[1:]:
        model = HistGradientBoostingClassifier(max_iter=100, class_weight="balanced",
                                               early_stopping=False, random_state=42)
        models.append(model.fit(matrix, np.tile(labels[train], len(raw))))
    return models


def choose(ranked, fraction, queue):
    groups = list(ranked.groupby("record", sort=False))
    limit = sum(ceil(fraction * len(block)) for _, block in groups)
    if queue == "Per-record":
        return pd.concat([block.head(ceil(fraction * len(block))) for _, block in groups])
    if queue == "Shared":
        return ranked.head(limit)
    reserved = pd.concat([block.head(ceil(.5 * fraction * len(block))) for _, block in groups])
    remaining = ranked.loc[~ranked.index.isin(reserved.index)]
    return pd.concat((reserved, remaining.head(limit - len(reserved))))


def assess(frame, audit, output):
    cohort = int(audit.reference_pvc.sum())
    total_references = audit.set_index("record").reference_pvc
    metrics, details = [], []
    for model in MODEL_NAMES:
        ranked = frame.sort_values([model, "record", "sample"], ascending=[False, True, True])
        for fraction in FRACTIONS:
            for queue in QUEUES:
                reviewed = choose(ranked, fraction, queue)
                found = reviewed.groupby("record").target.sum().reindex(total_references.index, fill_value=0)
                count = reviewed.groupby("record").size().reindex(total_references.index, fill_value=0)
                total = int(found.sum())
                record_recall = found[total_references.gt(0)] / total_references[total_references.gt(0)]
                metrics.append(dict(model=model, budget=fraction, queue=queue, reviewed=len(reviewed),
                                    found=total, reference_pvc=cohort, recall=total / cohort,
                                    precision=total / len(reviewed), mean_record_recall=record_recall.mean(),
                                    records_reviewed=int((count > 0).sum()),
                                    detection_matched_ap=average_precision_score(frame.target, frame[model])))
                for record in total_references.index:
                    details.append(dict(model=model, budget=fraction, queue=queue, record=record,
                                        reviewed=int(count[record]), found=int(found[record]),
                                        reference_pvc=int(total_references[record])))
    pd.DataFrame(metrics).to_csv(output / "external_metrics.csv", index=False)
    pd.DataFrame(details).to_csv(output / "external_by_record.csv", index=False)
    return metrics, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("mit", "noise", "incart", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bases = [args.incart / f"I{i:02}" for i in range(1, 76)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = list(executor.map(read_record, bases))
    frames, waves, rhythm, audits = zip(*jobs)
    audit = pd.DataFrame(audits)
    audit.to_csv(args.output / "external_audit.csv", index=False)
    print("Detection complete:", audit.select_dtypes("number").drop(columns="fs").sum().to_dict(), flush=True)
    frame = pd.concat(frames, ignore_index=True)
    waves, rhythm = np.concatenate(waves), np.concatenate(rhythm)
    models = train_models(args.mit, args.noise)
    print("Training complete", flush=True)
    designs = (rhythm, features(waves)["statistics"],
               *augment_design(waves, rhythm, True, features)[1:])
    for name, model, design in zip(MODEL_NAMES, models, designs):
        frame[name] = model.predict_proba(design)[:, 1]
    frame.to_csv(args.output / "external_scores.csv.gz", index=False,
                 compression={"method": "gzip", "mtime": 1})
    metrics, details = assess(frame, audit, args.output)
    # Include the highest-ranked robust candidates from every recording for waveform browsing.
    focus = frame.sort_values([MODEL_NAMES[2], "record", "sample"], ascending=[False, True, True])
    examples = {}
    for record, ranked in focus.groupby("record"):
        selected = ranked.head(4)
        examples[record] = [{"seconds": round(float(row.seconds), 2), "target": bool(row.target),
                             "matched": bool(row.matched), "score": round(float(row[MODEL_NAMES[2]]), 4),
                             "wave": np.round(waves[index], 4).tolist()}
                            for index, row in selected.iterrows()]
    payload = dict(metrics=metrics, records=details, examples=examples, audit=audits)
    (args.output / "demo_data.json").write_text(json.dumps(payload), encoding="utf-8")
    print(pd.DataFrame(metrics).query("budget == 0.10").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
