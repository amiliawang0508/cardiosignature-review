"""Development-only CardioSignature follow-up using the original subject split."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import wfdb

# Beat annotation types. Include all annotated beat locations when forming RR.
BEAT_TYPES = frozenset("NLRBAaJSVrFejnE/fQ?")
NOISE = ("bw", "ma", "em")
FILTER = butter(3, 20, fs=90, output="sos")


def rr_features(records, centers, ecg_directory):
    blocks = []
    for record in np.unique(records):
        marks = wfdb.rdann(str(ecg_directory / record), "atr")
        beats = np.unique(marks.sample[np.isin(marks.symbol, list(BEAT_TYPES))])
        locations = centers[records == record]
        selected = np.searchsorted(beats, locations)
        assert np.array_equal(beats[selected], locations)
        rr = np.diff(beats) / 360
        typical = pd.Series(rr).rolling(15, min_periods=1).median().to_numpy()
        previous = rr[np.maximum(selected - 1, 0)].copy()
        next_beat = rr[np.minimum(selected, len(rr) - 1)].copy()
        reference = typical[np.maximum(selected - 1, 0)].copy()
        # At recording edges, fall back to the available adjacent interval.
        both = (selected > 0) & (selected < len(beats) - 1)
        blocks.append(np.column_stack((previous, next_beat, previous / reference,
                                       next_beat / reference, previous / next_beat, both)))
    assert np.all(records[:-1] <= records[1:])
    return np.vstack(blocks)


def mix_artifact(waves, source, snr, rng):
    window = 252
    start = rng.integers(0, len(source) - window + 1, len(waves))
    snippets = source[start[:, None] + np.arange(window)[None, ::4]]
    snippets = np.column_stack((snippets, source[start + window - 1]))
    # Match the starter's normalized window grid after resampling.
    coordinates = np.linspace(0, 251, 64) / 4
    lower = np.minimum(coordinates.astype(int), 62)
    fraction = (coordinates - lower) / np.where(lower == 62, .75, 1.)
    snippets = snippets[:, lower] * (1 - fraction) + snippets[:, lower + 1] * fraction
    snippets -= snippets.mean(axis=1, keepdims=True)
    signal_rms = np.std(waves, axis=1, keepdims=True)
    rms = np.std(snippets, axis=1, keepdims=True).clip(1e-10)
    return waves + snippets * (signal_rms / rms) * 10 ** (-snr / 20)


def rank_metrics(labels, scores, records):
    budget = sum((np.count_nonzero(records == record) + 9) // 10 for record in np.unique(records))
    ranked = np.argsort(-scores, kind="stable")
    global_found = int(labels[ranked[:budget]].sum())
    individual = []
    for record in np.unique(records):
        member = ranked[records[ranked] == record]
        individual.append(int(labels[member[:(len(member) + 9) // 10]].sum()))
    return budget, int(labels.sum()), global_found, sum(individual), average_precision_score(labels, scores)


def linear():
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=1, class_weight="balanced", solver="liblinear", max_iter=2000, random_state=42))


def augment_design(waves, rhythm, filter_waves, feature_function):
    inputs = sosfiltfilt(FILTER, waves, axis=1) if filter_waves else waves
    values = feature_function(inputs)
    stats_rr = np.column_stack((values["statistics"], rhythm))
    return (values["statistics"], stats_rr,
            np.column_stack((stats_rr, values["signature_L3"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Extracted original CardioSignature project")
    parser.add_argument("--ecg", type=Path, required=True, help="Directory of original MIT-BIH waveform files")
    parser.add_argument("--noise", type=Path, required=True, help="Directory with bw, ma and em WFDB pairs")
    parser.add_argument("--output", type=Path, default=Path("robust_validation.csv"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from cardiosignature import features, load_mitdb, partition

    waves, labels, groups, records, centers, _ = load_mitdb(args.ecg)
    rhythm = rr_features(records, centers, args.ecg)
    train, valid, test = partition(groups, labels)
    assert not set(groups[train]) & set(groups[valid])
    assert not set(groups[valid]) & set(groups[test])
    print("Train", len(train), int(labels[train].sum()), "validation", len(valid),
          int(labels[valid].sum()), "records", sorted(set(records[valid])), flush=True)

    sources = {}
    for kind in NOISE:
        record = wfdb.rdrecord(str(args.noise / kind))
        assert record.fs == 360
        signal = record.p_signal[:, 0]
        assert np.isfinite(signal).all()
        gap = 360
        cut = len(signal) * 2 // 3
        sources[kind] = (signal[:cut - gap], signal[cut + gap:])
    rng = np.random.default_rng(38)
    training_waves = [waves[train]]
    for kind in NOISE:
        for snr in (6, 0):
            training_waves.append(mix_artifact(waves[train], sources[kind][0], snr, rng))
    training_waves = np.vstack(training_waves)
    training_rr = np.tile(rhythm[train], (1 + 2 * len(NOISE), 1))
    training_labels = np.tile(labels[train], 1 + 2 * len(NOISE))
    base_train = augment_design(waves[train], rhythm[train], False, features)
    base = linear().fit(base_train[0], labels[train])
    rr = linear().fit(base_train[1], labels[train])
    robust = augment_design(training_waves, training_rr, True, features)
    robust_models = [
        ("Robust statistics", 0, linear()),
        ("Robust statistics + RR", 1, linear()),
        ("Robust statistics + RR + L3", 2, linear()),
        ("Robust boosted statistics + RR", 1, HistGradientBoostingClassifier(
            max_iter=100, class_weight="balanced", early_stopping=False, random_state=42)),
        ("Robust boosted statistics + RR + L3", 2, HistGradientBoostingClassifier(
            max_iter=100, class_weight="balanced", early_stopping=False, random_state=42)),
    ]
    for name, index, estimator in robust_models:
        estimator.fit(robust[index], training_labels)
        print("Trained", name, flush=True)

    rows = []
    conditions = [("Original", waves[valid])]
    validation_rng = np.random.default_rng(73)
    for kind in NOISE:
        for snr in (6, 0):
            conditions.append((f"{kind} {snr} dB",
                               mix_artifact(waves[valid], sources[kind][1], snr, validation_rng)))
    for condition, windows in conditions:
        raw = augment_design(windows, rhythm[valid], False, features)
        filtered = augment_design(windows, rhythm[valid], True, features)
        predictions = [("Original statistics", base.predict_proba(raw[0])[:, 1]),
                       ("Statistics + RR", rr.predict_proba(raw[1])[:, 1])]
        predictions.extend((name, model.predict_proba(filtered[index])[:, 1])
                           for name, index, model in robust_models)
        for name, scores in predictions:
            rows.append((condition, name, *rank_metrics(labels[valid], scores, records[valid])))
        print("Evaluated", condition, flush=True)
    results = pd.DataFrame(rows, columns=["condition", "model", "k", "total_pvc",
                                          "global_pvc", "per_record_pvc", "AP"])
    results.to_csv(args.output, index=False)
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("Mean rank metrics over six noisy conditions:")
    print(results[results.condition.ne("Original")].groupby("model")[["global_pvc", "per_record_pvc", "AP"]]
          .mean().sort_values("global_pvc", ascending=False).to_string())


if __name__ == "__main__":
    main()
