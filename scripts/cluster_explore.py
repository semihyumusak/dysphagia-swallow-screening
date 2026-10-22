"""Fizyolojik/zamansal özelliklerle yutma kümeleme keşfi; seçim ölçütü: bootstrap kararlılığı (ARI), güzellik değil."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks, hilbert, sosfiltfilt
from scipy.stats import kurtosis
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from dysphagia.swallow_detect import FS, SOS, load_chunk  # noqa: E402

data, out = Path(sys.argv[1]), Path(sys.argv[2])
NAMES = ["mikrofon", "A-P", "S-I", "M-L"]
rows, subj, dur, envs, ids = [], [], [], [], []
for npy in sorted((data / "signals").glob("*.npy")):
    csv = data / "labels" / (npy.stem + ".csv")
    if not csv.exists():
        continue
    x, ev = load_chunk(npy, csv)
    x = sosfiltfilt(SOS, x, axis=0)
    x = x / (np.median(np.abs(x), axis=0) + 1e-9)
    for s, e in ev:
        seg = x[s:e]
        if len(seg) < 400:
            continue
        env = np.stack([np.convolve(np.abs(hilbert(seg[:, c])), np.ones(100) / 100, "same") for c in range(4)], 1)
        T = len(seg) / FS
        f = [np.log(T)]
        for c in range(4):
            en = env[:, c]
            pk = en.argmax() / len(en)                      # tepe konumu (0-1)
            f += [pk, np.log(en.max()), np.log(en.mean()), kurtosis(en),
                  len(find_peaks(en, prominence=0.3 * en.max())[0]),
                  (en > 0.5 * en.max()).mean()]              # yarı-maks genişlik oranı
        lags = [(env[:, c].argmax() - env[:, 1].argmax()) / FS for c in (0, 2, 3)]
        f += lags
        rows.append(f); subj.append(npy.stem[:5]); dur.append(T); ids.append((npy.stem, s, e))
        envs.append(np.stack([np.interp(np.linspace(0, len(en) - 1, 100), np.arange(len(en)), env[:, c]) for c in range(4)]))
F, subj, dur, envs, ids = np.array(rows), np.array(subj), np.array(dur), np.array(envs), np.array(ids, dtype=object)
keep = np.array([(subj == s_).sum() >= 3 for s_ in subj])
F, subj, dur, envs, ids = F[keep], subj[keep], dur[keep], envs[keep], ids[keep]
F_raw = F.copy()
for sid in np.unique(subj):  # kişi içi merkezleme
    m = subj == sid
    F[m] -= F[m].mean(0)
Z = StandardScaler().fit_transform(F)
Z = np.clip(Z, -4, 4)
Zp = PCA(0.95, random_state=0).fit_transform(Z)

def stability(k, n=20):
    rng = np.random.default_rng(0)
    base = GaussianMixture(k, random_state=0, n_init=3).fit(Zp)
    sc = []
    for _ in range(n):
        idx = rng.choice(len(Zp), len(Zp))
        m = GaussianMixture(k, random_state=1, n_init=2).fit(Zp[idx])
        sc.append(adjusted_rand_score(base.predict(Zp), m.predict(Zp)))
    return np.mean(sc)

res = {k: (stability(k), silhouette_score(Zp, GaussianMixture(k, random_state=0, n_init=3).fit_predict(Zp))) for k in range(2, 8)}
for k, (st, si) in res.items():
    print(f"k={k} ARI-kararlılık={st:.2f} silhouette={si:.2f}")
best = max(res, key=lambda k: res[k][0])
lab = GaussianMixture(best, random_state=0, n_init=3).fit_predict(Zp)
emb = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(Zp)
print("seçilen k:", best, "n:", len(F))

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ax[0].scatter(*emb.T, c=lab, cmap="tab10", s=6); ax[0].set_title(f"GMM kümeleri (k={best}, kararlılık ARI={res[best][0]:.2f})")
sc = ax[1].scatter(*emb.T, c=np.log(dur), cmap="viridis", s=6); plt.colorbar(sc, ax=ax[1], label="log süre")
ax[1].set_title("Aynı gömme: süre")
cn = ["logT"] + [f"{n}:{m}" for n in NAMES for m in ("tepe konum", "log max", "log ort", "kurtosis", "#tepe", "genişlik")] + ["lag mik", "lag S-I", "lag M-L"]
prof = np.array([Z[lab == k].mean(0) for k in range(best)])
sel = np.argsort(-np.abs(prof).max(0))[:12]
im = ax[2].imshow(prof[:, sel], cmap="coolwarm", vmin=-1.2, vmax=1.2, aspect="auto")
ax[2].set_xticks(range(len(sel))); ax[2].set_xticklabels([cn[i] for i in sel], rotation=60, ha="right", fontsize=7)
ax[2].set_yticks(range(best)); ax[2].set_yticklabels([f"K{k} n={(lab==k).sum()}" for k in range(best)])
ax[2].set_title("Kümeyi ayıran özellikler (z-skor)"); plt.colorbar(im, ax=ax[2])
for a in ax[:2]: a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(out / "swallow_clusters_explore.png", dpi=140)

# --- Yorumlanabilir eksenler: hiyoid hareketi vekili ve parçalanma ---
iAP, iSI = 1 + 6 * 1, 1 + 6 * 2             # A-P, S-I bloklarının başı
amp = (Z[:, iAP + 1] + Z[:, iSI + 1]) / 2    # log max (kişi-içi z): ivme genliği
frag = (Z[:, iAP + 4] + Z[:, iSI + 4] + Z[:, iAP + 5] + Z[:, iSI + 5]) / 4  # #tepe + genişlik
risk = int(np.argmin([amp[lab == k].mean() for k in range(best)]))
cols = ["#2b7bba", "#d7301f"]
fig, ax = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [1.2, 1, 1]})
for k in range(best):
    m = lab == k
    nm = "Aday 'atipik' (düşük genlik, parçalı)" if k == risk else "Tipik (tek, keskin, yüksek genlik)"
    ax[0].scatter(amp[m], frag[m], s=7, alpha=.55, c=cols[int(k == risk)], label=f"{nm}  n={m.sum()}")
ax[0].set_xlabel("A-P + S-I ivme genliği (kişinin kendi ortalamasına göre, z)")
ax[0].set_ylabel("Parçalanma: tepe sayısı + yayvanlık (z)")
ax[0].axhline(0, c="gray", lw=.5); ax[0].axvline(0, c="gray", lw=.5); ax[0].legend(fontsize=8, loc="upper right")
ax[0].set_title(f"Yutma paterni haritası (GMM k=2, bootstrap ARI={res[best][0]:.2f})")
t = np.linspace(0, 1, 100)
for j, c in enumerate([1, 2]):
    for k in range(best):
        e = envs[lab == k][:, c]
        e = e / e.max(1, keepdims=True)
        md, lo, hi = np.median(e, 0), np.percentile(e, 25, 0), np.percentile(e, 75, 0)
        cl = cols[int(k == risk)]
        ax[1 + j].plot(t, md, c=cl, lw=2); ax[1 + j].fill_between(t, lo, hi, color=cl, alpha=.2)
    ax[1 + j].set_title(f"{NAMES[c]} zarfı (normalize, medyan ± IQR)"); ax[1 + j].set_xlabel("normalize yutma zamanı")
plt.suptitle("KEŞİFSEL: kümeler etiketsiz veriden; klinik risk ile ilişkisi DOĞRULANMADI (VFSS/PAS etiketi yok)", fontsize=10, color="#a00")
plt.tight_layout(); plt.savefig(out / "swallow_pattern_map.png", dpi=140)
for k in range(best):
    m = lab == k
    print(f"K{k}{' (aday atipik)' if k == risk else ''}: n={m.sum()} medyan süre={np.median(dur[m]):.2f}s "
          f"katılımcı sayısı={len(set(subj[m]))} amp={amp[m].mean():.2f} frag={frag[m].mean():.2f}")
# Katılımcı düzeyi: atipik yutma oranı dağılımı
rate = np.array([(lab[subj == s_] == risk).mean() for s_ in np.unique(subj)])
print(f"katılımcı başına atipik oranı: medyan={np.median(rate):.2f} IQR=({np.percentile(rate,25):.2f}-{np.percentile(rate,75):.2f}) >%75 olan={np.mean(rate>.75):.2f}")

np.savez(out / "cluster_explore.npz", F_raw=F_raw, Z=Z, Zp=Zp, lab=lab, risk=risk, subj=subj, dur=dur,
         envs=envs, rec=np.array([i[0] for i in ids]), start=np.array([i[1] for i in ids]), end=np.array([i[2] for i in ids]))
