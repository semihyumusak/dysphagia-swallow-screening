"""Zengin özellikli kümeleme: yutma başına, süre-normalize log-spektrogram (4 kanal) + kişi içi merkezleme."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import zoom
from scipy.signal import spectrogram
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from dysphagia.swallow_detect import FS, SOS, load_chunk  # noqa: E402
from scipy.signal import sosfiltfilt  # noqa: E402

data, out = Path(sys.argv[1]), Path(sys.argv[2])
F, dur, subj, specs = [], [], [], []
for npy in sorted((data / "signals").glob("*.npy")):
    csv = data / "labels" / (npy.stem + ".csv")
    if not csv.exists():
        continue
    x, ev = load_chunk(npy, csv)
    x = sosfiltfilt(SOS, x, axis=0)
    x = x / (np.median(np.abs(x), axis=0) + 1e-9)
    for s, e in ev:
        pad = int(0.1 * FS)
        seg = x[max(s - pad, 0):e + pad]
        if len(seg) < 512:
            continue
        chans = []
        for c in range(4):
            f, t, S = spectrogram(seg[:, c], FS, nperseg=256, noverlap=192)
            S = np.log(S[(f >= 5) & (f <= 1500)] + 1e-8)
            chans.append(zoom(S, (16 / S.shape[0], 24 / S.shape[1]), order=1))
        specs.append(np.stack(chans)); F.append(np.concatenate([c.ravel() for c in chans]))
        dur.append((e - s) / FS); subj.append(npy.stem[:5])
F, dur, subj, specs = np.array(F), np.array(dur), np.array(subj), np.array(specs)
keep = np.array([(subj == s_).sum() >= 3 for s_ in subj])
F, dur, subj, specs = F[keep], dur[keep], subj[keep], specs[keep]
for sid in np.unique(subj):
    m = subj == sid
    F[m] -= F[m].mean(0)
Zp = PCA(30, random_state=0).fit_transform(StandardScaler().fit_transform(F))
emb = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(Zp)
sils = {k: silhouette_score(Zp, KMeans(k, n_init=10, random_state=0).fit_predict(Zp)) for k in range(2, 8)}
best = max(sils, key=sils.get)
lab = KMeans(best, n_init=10, random_state=0).fit_predict(Zp)
big = np.array([(subj == s_).sum() >= 6 for s_ in subj])
acc = cross_val_score(KNeighborsClassifier(5), Zp[big], subj[big], cv=3).mean()
print(f"yutma={len(F)} k={best} silhouette={sils[best]:.3f} kimlik-kNN={acc:.3f}")
print({k: round(v, 3) for k, v in sils.items()})

fig, ax = plt.subplots(1, 2, figsize=(11, 5))
ax[0].scatter(*emb.T, c=lab, cmap="tab10", s=6); ax[0].set_title(f"Spektrogram özellikleri, kişi-merkezli (k={best}, sil={sils[best]:.2f})")
sc = ax[1].scatter(*emb.T, c=np.log(dur), cmap="viridis", s=6); plt.colorbar(sc, ax=ax[1], label="log süre")
for a in ax: a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(out / "swallow_clusters_spectro.png", dpi=140)

fig, ax = plt.subplots(best, 4, figsize=(9, 1.8 * best))
ax = np.atleast_2d(ax)
for k in range(best):
    for c, n in enumerate(["mikrofon", "A-P", "S-I", "M-L"]):
        ax[k, c].imshow(specs[lab == k][:, c].mean(0), origin="lower", aspect="auto", cmap="magma")
        ax[k, c].set_xticks([]); ax[k, c].set_yticks([])
        if k == 0: ax[k, c].set_title(n, fontsize=9)
    ax[k, 0].set_ylabel(f"K{k}\nn={(lab==k).sum()}\n{np.median(dur[lab==k]):.2f}s", fontsize=8)
plt.suptitle("Küme ortalama spektrogramları (x: normalize zaman, y: 5-1500 Hz)", fontsize=9)
plt.tight_layout(); plt.savefig(out / "swallow_cluster_spectra.png", dpi=140)
