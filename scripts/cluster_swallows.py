"""Etiketli yutmaları (Zenodo 4539695) denetimsiz olarak kümeler ve 2B gömme çizer."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from dysphagia.swallow_detect import FS, WIN, load_chunk, window_features  # noqa: E402

data, out = Path(sys.argv[1]), Path(sys.argv[2])
center = "--center" in sys.argv
suffix = "_centered" if center else ""
out.mkdir(exist_ok=True, parents=True)
F, dur, subj = [], [], []
for npy in sorted((data / "signals").glob("*.npy")):
    csv = data / "labels" / (npy.stem + ".csv")
    if not csv.exists():
        continue
    x, ev = load_chunk(npy, csv)
    if len(x) < WIN:
        continue
    f, c = window_features(x)
    for s, e in ev:
        m = (c >= s) & (c <= e)
        if m.sum() == 0:
            continue
        F.append(f[m].mean(0)); dur.append((e - s) / FS); subj.append(npy.stem[:5])
F, dur, subj = np.array(F), np.array(dur), np.array(subj)
F = np.column_stack([F, np.log(dur)])
if center:  # kişi içi normalizasyon: katılımcı ortalamasını çıkar (>=3 yutma), global std ile ölçekle
    Fc = F.copy()
    for sid in np.unique(subj):
        m = subj == sid
        if m.sum() >= 3:
            Fc[m] -= F[m].mean(0)
    keep = np.array([(subj == s_).sum() >= 3 for s_ in subj])
    F, dur, subj, Fc = F[keep], dur[keep], subj[keep], Fc[keep]
    F = Fc
Z = StandardScaler().fit_transform(F)
Zp = PCA(0.95, random_state=0).fit_transform(Z)
emb = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(Zp)
best = max(range(2, 8), key=lambda k: silhouette_score(Zp, KMeans(k, n_init=10, random_state=0).fit_predict(Zp)))
lab = KMeans(best, n_init=10, random_state=0).fit_predict(Zp)
sil = silhouette_score(Zp, lab)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
big = np.array([(subj == s_).sum() >= 6 for s_ in subj])
sid_acc = cross_val_score(KNeighborsClassifier(5), Zp[big], subj[big], cv=3).mean()
print(f"yutma={len(F)} k={best} silhouette={sil:.3f} katilimci-kimligi kNN dogrulugu={sid_acc:.3f} (rastgele~{1/len(set(subj[big])):.3f})")

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
sc = ax[0].scatter(*emb.T, c=lab, cmap="tab10", s=6)
ax[0].set_title(f"t-SNE: k-means kümeleri (k={best}, silhouette={sil:.2f})")
sc = ax[1].scatter(*emb.T, c=dur, cmap="viridis", s=6)
plt.colorbar(sc, ax=ax[1], label="süre (sn)"); ax[1].set_title("Aynı gömme: yutma süresi")
names = ["mikrofon", "A-P", "S-I", "M-L"]
prof = np.array([F[lab == k][:, 4:8].mean(0) for k in range(best)])  # bant güçleri 4 kanal x ...
cols = [i for i in range(F.shape[1])]
# Küme profili: kanal başına log-RMS (özellik 0-3), z-skor
rms = np.array([Z[lab == k][:, :4].mean(0) for k in range(best)])
im = ax[2].imshow(rms, cmap="coolwarm", vmin=-1.5, vmax=1.5, aspect="auto")
ax[2].set_xticks(range(4)); ax[2].set_xticklabels(names)
ax[2].set_yticks(range(best)); ax[2].set_yticklabels([f"K{k} (n={(lab==k).sum()})" for k in range(best)])
ax[2].set_title("Küme başına kanal enerjisi (z-skor)"); plt.colorbar(im, ax=ax[2])
for a in ax[:2]:
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(out / f"swallow_clusters{suffix}.png", dpi=140)

# Katılımcı etkisi: aynı katılımcının yutmaları ne kadar bir arada?
top = [s for s in np.unique(subj) if (subj == s).sum() >= 8][:8]
fig, a = plt.subplots(figsize=(6, 5))
a.scatter(*emb.T, c="lightgray", s=4)
for s in top:
    m = subj == s; a.scatter(*emb[m].T, s=14, label=s)
a.legend(fontsize=7); a.set_title("Aynı katılımcıların yutmaları"); a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(out / f"swallow_clusters_by_subject{suffix}.png", dpi=140)
