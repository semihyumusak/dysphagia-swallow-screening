import numpy as np
from scipy.signal import butter, filtfilt, welch
from scipy.stats import kurtosis, skew


def _band(x, fs, lo, hi):
    b, a = butter(3, [lo / (fs / 2), hi / (fs / 2)], "band")
    return filtfilt(b, a, x)


def strain_features(x, fs):
    """x: (n, ch). Kanal başına istatistik + kanallar arası gecikme/korelasyon."""
    f = {}
    for i in range(x.shape[1]):
        s = x[:, i] - np.median(x[:, i])
        hi = min(10.0, fs / 2 - 1)
        s = _band(s, fs, 0.3, hi)
        f[f"s{i}_ptp"] = np.ptp(s)
        f[f"s{i}_std"] = s.std()
        f[f"s{i}_skew"] = skew(s)
        f[f"s{i}_kurt"] = kurtosis(s)
        f[f"s{i}_dur"] = (np.abs(s) > 0.25 * np.abs(s).max()).sum() / fs
        fr, p = welch(s, fs, nperseg=min(len(s), 256))
        f[f"s{i}_cf"] = (fr * p).sum() / (p.sum() + 1e-12)
    if x.shape[1] >= 2:
        a, b = x[:, 0] - x[:, 0].mean(), x[:, 1] - x[:, 1].mean()
        cc = np.correlate(a, b, "full") / (a.std() * b.std() * len(a) + 1e-12)
        lag = np.argmax(cc) - (len(a) - 1)
        f["xcorr_max"], f["xcorr_lag_s"] = cc.max(), lag / fs
    return f


def audio_features(x, fs):
    n = len(x)
    f = {"a_rms": np.sqrt((x ** 2).mean()), "a_zcr": (np.diff(np.sign(x)) != 0).mean()}
    fr, p = welch(x, fs, nperseg=min(n, 2048))
    p = p / (p.sum() + 1e-12)
    f["a_centroid"] = (fr * p).sum()
    f["a_bw"] = np.sqrt(((fr - f["a_centroid"]) ** 2 * p).sum())
    for lo, hi in [(0, 300), (300, 1000), (1000, 3000), (3000, 8000)]:
        f[f"a_band_{lo}_{hi}"] = p[(fr >= lo) & (fr < hi)].sum()
    env = np.convolve(np.abs(x), np.ones(int(0.02 * fs)) / int(0.02 * fs), "same")
    f["a_env_max"], f["a_env_p95"] = env.max(), np.percentile(env, 95)
    f["a_dur"] = (env > 0.2 * env.max()).sum() / fs
    return f
