"""Difficulty check for a split: hand-crafted window features + random forest.

If a simple feature classifier already scores ~1.0 on every fold, the benchmark cannot
separate the models we care about (gate G0b). This is not a baseline for the paper.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score


def windows(x, n=2048, hop=1024):
    starts = np.arange(0, len(x) - n + 1, hop)
    return np.stack([x[s:s + n] for s in starts])


def features(W):
    W = np.asarray(W, np.float64)
    rms = np.sqrt((W ** 2).mean(1))
    peak = np.abs(W).max(1)
    crest = peak / (rms + 1e-9)
    ku = kurtosis(W, axis=1)
    sk = skew(W, axis=1)
    dstd = np.diff(W, axis=1).std(1)
    spec = np.abs(np.fft.rfft(W * np.hanning(W.shape[1]), axis=1)) ** 2
    bands = np.array_split(spec[:, 1:], 8, axis=1)
    band_e = np.log10(np.stack([b.sum(1) for b in bands], 1) + 1e-12)
    return np.column_stack([rms, peak, crest, ku, sk, dstd, band_e])


def run_fold(codes, part, label_of, seed=0, n=2048, hop=1024):
    """codes: {fid: int16 array}; part: {'train','val','test': [fid]}; label_of: {fid: class}.
    Fixed hyperparameters (no tuning), trained on train + val, scored on test windows."""
    def xy(fids):
        X, Y = [], []
        for f in fids:
            W = windows(codes[f], n, hop)
            X.append(features(W))
            Y.append(np.full(len(W), label_of[f]))
        return np.vstack(X), np.concatenate(Y)

    Xtr, ytr = xy(list(part["train"]) + list(part["val"]))
    Xte, yte = xy(part["test"])
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    p = clf.predict(Xte)
    return dict(macro_f1=round(float(f1_score(yte, p, average="macro")), 4),
                recall_per_class=[round(float(v), 4)
                                  for v in recall_score(yte, p, average=None)],
                n_test_windows=int(len(yte)))
