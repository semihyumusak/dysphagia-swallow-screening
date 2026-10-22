import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data
from .features import audio_features, strain_features


def build_trial_table(data_dir, schema):
    man, part = data.load_tables(data_dir, schema)
    d, rows = Path(data_dir), []
    for r in man.itertuples():
        try:
            f = {}
            x, fs = data.load_strain(d / r.strain_path, schema["strain_jsonl"])
            f.update(strain_features(x, fs))
            a, afs = data.load_audio(d / r.audio_path)
            f.update(audio_features(a, afs))
        except Exception as e:  # eksik/atlanmış görevler beklenir
            print(f"atlandı {r.subject_id}/{r.trial_id}: {e}")
            continue
        f.update(subject_id=r.subject_id, trial_id=r.trial_id, task=str(r.task))
        rows.append(f)
    df = pd.DataFrame(rows)
    pref = tuple(p.lower() for p in schema["swallow_task_prefixes"])
    df["is_swallow"] = df.task.str.lower().str.startswith(pref).astype(int)
    return df.merge(part[["subject_id", "dysphagia"]], on="subject_id", how="left")


def _models():
    return {
        "logreg": make_pipeline(SimpleImputer(), StandardScaler(),
                                LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")),
        "rf": make_pipeline(SimpleImputer(),
                            RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=0)),
    }


def _sens_spec(y, p, thr=0.5):
    yh = p >= thr
    return float(((yh == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)), \
        float(((yh == 0) & (y == 0)).sum() / max((y == 0).sum(), 1))


def grouped_cv(X, y, groups, name, n_splits=5, seeds=(0, 1, 2)):
    """Konuşmacıya/katılımcıya göre ayrılmış CV: aynı kişi hem eğitimde hem testte olmaz."""
    out = []
    for s in seeds:
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=s)
        pred = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            m = _models()[name].fit(X[tr], y[tr])
            pred[te] = m.predict_proba(X[te])[:, 1]
        se, sp = _sens_spec(y, pred)
        out.append((roc_auc_score(y, pred), se, sp))
    a = np.array(out)
    return {"auroc_mean": a[:, 0].mean(), "auroc_sd": a[:, 0].std(),
            "sens": a[:, 1].mean(), "spec": a[:, 2].mean()}


def run(data_dir, schema_path, out_dir):
    schema = data.load_schema(schema_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = build_trial_table(data_dir, schema)
    df.to_csv(out / "features.csv", index=False)
    feat = [c for c in df.columns if c.startswith(("s0", "s1", "xcorr", "a_"))]
    res = {"n_subjects": int(df.subject_id.nunique()), "n_trials": len(df)}

    # Görev A: yutma vs yutma-dışı (deneme düzeyi, katılımcı-gruplu CV)
    X, y, g = df[feat].values, df.is_swallow.values, df.subject_id.values
    res["A_swallow_vs_non"] = {m: grouped_cv(X, y, g, m) for m in _models()}

    # Görev B: disfaji vs sağlıklı (yalnızca yutma denemeleri -> katılımcı ortalaması)
    sw = df[(df.is_swallow == 1) & df.dysphagia.notna()]
    sub = sw.groupby("subject_id")[feat].mean()
    lab = sw.groupby("subject_id").dysphagia.first().loc[sub.index]
    res["B_dysphagia_per_subject"] = {"n": len(sub), "n_pos": int(lab.sum())}
    if lab.sum() >= 5 and (len(lab) - lab.sum()) >= 5:
        res["B_dysphagia_per_subject"].update(
            {m: grouped_cv(sub.values, lab.values, sub.index.values, m) for m in _models()})
    json.dump(res, open(out / "metrics.json", "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))
    return res
