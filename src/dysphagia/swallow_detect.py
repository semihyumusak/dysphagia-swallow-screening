"""Zenodo 4539695 (HRCA, Khalifa ve ark.) üzerinde yutma olayı tespiti.

Sinyal: N x 4 (mikrofon, A-P, S-I, M-L), 4 kHz. Etiket: video karesi (60 fps) cinsinden başlangıç/bitiş.
Pencere düzeyinde sınıflandırma + olay düzeyinde değerlendirme; CV katılımcıya göre ayrılır.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_closing, binary_opening, label
from scipy.signal import butter, sosfiltfilt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

FS, VFPS = 4000, 60
WIN, HOP = int(0.4 * FS), int(0.1 * FS)
BANDS = [(5, 50), (50, 200), (200, 600), (600, 1500)]
SOS = butter(3, 5, "high", fs=FS, output="sos")


def load_chunk(npy, csv):
    x = np.load(npy)
    lab = pd.read_csv(csv)
    ev = [(int(s * FS / VFPS), int(e * FS / VFPS)) for s, e in zip(lab.start, lab.end)]
    return x, ev


def window_features(x):
    x = sosfiltfilt(SOS, x, axis=0)
    x = x / (np.median(np.abs(x), axis=0) + 1e-9)  # kayıt içi robust ölçek
    n = (len(x) - WIN) // HOP + 1
    idx = np.arange(WIN)[None] + HOP * np.arange(n)[:, None]
    w = x[idx]                                      # (n, WIN, 4)
    f = [np.log(np.sqrt((w ** 2).mean(1)) + 1e-9), np.log(np.ptp(w, 1) + 1e-9),
         (np.diff(np.sign(w), axis=1) != 0).mean(1)]
    sp = np.abs(np.fft.rfft(w * np.hanning(WIN)[None, :, None], axis=1)) ** 2
    fr = np.fft.rfftfreq(WIN, 1 / FS)
    tot = sp.sum(1) + 1e-12
    for lo, hi in BANDS:
        f.append(np.log(sp[:, (fr >= lo) & (fr < hi)].sum(1) / tot + 1e-9))
    f.append((sp * fr[None, :, None]).sum(1) / tot)
    feats = np.concatenate(f, axis=1)
    centers = HOP * np.arange(n) + WIN // 2
    return feats, centers


def build(data_dir):
    d = Path(data_dir)
    X, y, g, cid, ctr = [], [], [], [], []
    for npy in sorted((d / "signals").glob("*.npy")):
        csv = d / "labels" / (npy.stem + ".csv")
        if not csv.exists():
            continue
        x, ev = load_chunk(npy, csv)
        if len(x) < WIN:
            continue
        f, c = window_features(x)
        yy = np.zeros(len(c), int)
        for s, e in ev:
            yy[(c >= s) & (c <= e)] = 1
        X.append(f); y.append(yy); ctr.append(c)
        g += [npy.stem[:5]] * len(c); cid += [npy.stem] * len(c)
    return np.vstack(X), np.concatenate(y), np.array(g), np.array(cid), np.concatenate(ctr)


def events_from_prob(p, thr, min_len=3, gap=3):
    m = binary_closing(p >= thr, np.ones(gap)) if gap > 1 else p >= thr
    m = binary_opening(m, np.ones(min_len))
    lab, n = label(m)
    return [(np.where(lab == i)[0][0], np.where(lab == i)[0][-1]) for i in range(1, n + 1)]


def event_eval(data_dir, cid, ctr, prob, thr):
    """Olay eşleşmesi: tahmin merkezi gerçek aralıkta (±0.2 sn) ise TP."""
    d = Path(data_dir)
    tp = fp = fn = 0
    for c in np.unique(cid):
        m = cid == c
        pc, cc = prob[m], ctr[m]
        _, ev = load_chunk(d / "signals" / f"{c}.npy", d / "labels" / f"{c}.csv")
        pred = events_from_prob(pc, thr)
        pred_s = [(cc[a], cc[b]) for a, b in pred]
        tol = int(0.2 * FS)
        hit_gt = set()
        for a, b in pred_s:
            match = [i for i, (s, e) in enumerate(ev) if a <= e + tol and b >= s - tol]
            if match:
                tp += 1; hit_gt.update(match)
            else:
                fp += 1
        fn += len(ev) - len(hit_gt)
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-9)}


def run(data_dir, out_dir, folds=5):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    X, y, g, cid, ctr = build(data_dir)
    print(f"pencere={len(y)} pozitif={y.mean():.3f} katılımcı={len(set(g))} kayıt={len(set(cid))}")
    prob = np.zeros(len(y))
    for tr, te in GroupKFold(folds).split(X, y, g):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced",
                                           random_state=0).fit(X[tr], y[tr])
        prob[te] = m.predict_proba(X[te])[:, 1]
    res = {"n_windows": int(len(y)), "n_participants": int(len(set(g))), "pos_rate": float(y.mean()),
           "window_auroc": float(roc_auc_score(y, prob)), "window_auprc": float(average_precision_score(y, prob)),
           "event": {str(t): event_eval(data_dir, cid, ctr, prob, t) for t in (0.5, 0.6, 0.7)}}
    # katılımcı bazlı bootstrap AUROC güven aralığı
    rng, ids = np.random.default_rng(0), np.array(sorted(set(g)))
    bs = []
    for _ in range(200):
        pick = rng.choice(ids, len(ids))
        mk = np.concatenate([np.where(g == p)[0] for p in pick])
        if 0 < y[mk].sum() < len(mk):
            bs.append(roc_auc_score(y[mk], prob[mk]))
    res["window_auroc_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    json.dump(res, open(out / "zenodo_metrics.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
    return res
