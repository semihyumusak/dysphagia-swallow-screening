"""Uzman olmayan okuyucu için sade, açıklamalı grafikler (cluster_explore.py çıktısını kullanır)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks, hilbert, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from dysphagia.swallow_detect import FS, SOS  # noqa: E402

data, res = Path(sys.argv[1]), Path(sys.argv[2])
figdir = Path(sys.argv[3]) if len(sys.argv) > 3 else res
d = np.load(res / "cluster_explore.npz", allow_pickle=True)
F, Zp, lab, risk, subj, dur = d["F_raw"], d["Zp"], d["lab"], int(d["risk"]), d["subj"], d["dur"]
atyp = lab == risk
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#222222", "#6b6b6b"
NOTE = ("Not: Bu gruplar etiketsiz veriden bilgisayarla bulundu. 'Atipik' grubun gerçekten daha riskli olduğu "
        "henüz kanıtlanmadı\n(veride aspirasyon / röntgen etiketi yok; tüm katılımcılar zaten disfaji hastası).")
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})

# ---------- 1) İki örnek yutma ----------
def example(mask):
    c = Zp[mask].mean(0)
    i = np.where(mask)[0]
    return i[np.argmin(((Zp[i] - c) ** 2).sum(1))]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, idx, col, title, expl in [
    (axes[0], example(~atyp), BLUE, "Tipik yutma", "Tek, güçlü ve kısa bir hareket:\ngırtlak bir kez hızla yukarı-öne kalkıyor."),
    (axes[1], example(atyp), ORANGE, "Atipik yutma (aday)", "Zayıf ve dağınık hareket, birden çok küçük tepe:\nyutma parça parça / tekrar deneniyor olabilir.")]:
    x = np.load(data / "signals" / f"{d['rec'][idx]}.npy")
    x = sosfiltfilt(SOS, x, axis=0); x = x / (np.median(np.abs(x), axis=0) + 1e-9)
    s, e = int(d["start"][idx]), int(d["end"][idx]); pad = int(0.4 * FS)
    a, b = max(s - pad, 0), min(e + pad, len(x))
    sig = x[a:b, 2]
    env = np.convolve(np.abs(hilbert(sig)), np.ones(200) / 200, "same")
    t = (np.arange(a, b) - s) / FS
    ax.axvspan(0, (e - s) / FS, color=col, alpha=.08, lw=0)
    ax.plot(t, sig, color="#c9c9c9", lw=.6)
    ax.plot(t, env, color=col, lw=2.2)
    seg = env[s - a:e - a]
    pk, _ = find_peaks(seg, prominence=.3 * seg.max())
    ax.plot(t[s - a + pk], seg[pk], "o", ms=8, color=col, mec="white", mew=2)
    ax.set_title(title, color=INK, fontsize=14, loc="left", fontweight="bold", pad=40)
    ax.text(0, 1.02, expl, transform=ax.transAxes, va="bottom", fontsize=10.5, color=INK)
    ax.set_xlabel("zaman (saniye; 0 = yutmanın başı)")
axes[0].set_ylabel("boyun hareketi (göreli)")
fig.text(0.01, 0.015, f"Renkli alan = yutma süresi.  ● = sayılan hareket tepesi.  Gri: ham sinyal, renkli çizgi: sinyalin gücü.",
         fontsize=9.5, color=MUTED)
fig.suptitle("Boyundaki sensör iki farklı yutma şekli görüyor", fontsize=16, x=0.01, ha="left", color=INK)
plt.tight_layout(rect=(0, .05, 1, .95)); plt.savefig(figdir / "plain_1_ornek_yutmalar.png", dpi=150); plt.close()

# ---------- 2) Gruplar hangi açıdan farklı? ----------
iAP, iSI = 1 + 6, 1 + 12
logmax = (F[:, iAP + 1] + F[:, iSI + 1]) / 2
rel = np.empty(len(F))
for sid in np.unique(subj):
    m = subj == sid
    rel[m] = 100 * np.exp(logmax[m] - logmax[m].mean())
peaks = (F[:, iAP + 4] + F[:, iSI + 4]) / 2
metrics = [("Hareketin gücü", "kişinin ortalamasına göre %", rel, "{:.0f}%"),
           ("Hareket tepesi sayısı", "yutma başına", peaks, "{:.1f}"),
           ("Yutma süresi", "saniye", dur, "{:.2f} sn")]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
for ax, (title, unit, v, fmt) in zip(axes, metrics):
    for j, (m, col, name) in enumerate([(~atyp, BLUE, "Tipik"), (atyp, ORANGE, "Atipik")]):
        med, q1, q3 = np.median(v[m]), np.percentile(v[m], 25), np.percentile(v[m], 75)
        ax.bar(j, med, width=.55, color=col, edgecolor="white", linewidth=2)
        ax.plot([j, j], [q1, q3], color=INK, lw=1.2); ax.plot([j - .08, j + .08], [q1, q1], color=INK, lw=1.2)
        ax.plot([j - .08, j + .08], [q3, q3], color=INK, lw=1.2)
        ax.text(j, q3 * 1.03, fmt.format(med), ha="center", va="bottom", fontsize=12, color=INK, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"Tipik\n(n={(~atyp).sum()})", f"Atipik\n(n={atyp.sum()})"])
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold")
    ax.set_ylabel(unit, color=MUTED); ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
fig.suptitle("Atipik yutmalar daha zayıf ve daha parçalı; süre ise hemen hemen aynı",
             fontsize=16, x=0.01, ha="left", color=INK)
fig.text(0.01, 0.01, "Çubuk = ortanca (medyan) yutma; ince dikey çizgi = yutmaların ortadaki yarısının aralığı.\n" + NOTE,
         fontsize=9, color=MUTED)
plt.tight_layout(rect=(0, .14, 1, .92)); plt.savefig(figdir / "plain_2_grup_farklari.png", dpi=150); plt.close()

# ---------- 3) Hasta başına atipik oranı ----------
ids = np.unique(subj)
rate = np.array([atyp[subj == s_].mean() * 100 for s_ in ids])
bins = [0, 25, 50, 75, 100.01]
cnt = np.histogram(rate, bins)[0]
labels = ["%0–25\n(çoğu tipik)", "%25–50", "%50–75", "%75–100\n(çoğu atipik)"]
shades = ["#cde2fb", "#fbd3c2", "#f4a07c", ORANGE]
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.bar(range(4), cnt, color=shades, edgecolor="white", linewidth=2, width=.7)
for i, c in enumerate(cnt):
    ax.text(i, c + 1, f"{c} hasta\n(%{100 * c / len(ids):.0f})", ha="center", va="bottom", fontsize=11, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(labels)
ax.set_xlabel("Hastanın yutmalarının yüzde kaçı atipik?"); ax.set_ylabel("hasta sayısı", color=MUTED)
ax.set_ylim(0, cnt.max() * 1.3)
ax.set_title(f"Hastaların çoğunda atipik yutmalar ağırlıkta\n({len(ids)} hasta, en az 3 yutması olanlar)",
             loc="left", fontsize=14, color=INK, fontweight="bold")
fig.text(0.01, 0.01, NOTE, fontsize=9, color=MUTED)
plt.tight_layout(rect=(0, .1, 1, 1)); plt.savefig(figdir / "plain_3_hasta_bazinda.png", dpi=150); plt.close()
print("tamam", cnt, np.median(rel[~atyp]), np.median(rel[atyp]))
