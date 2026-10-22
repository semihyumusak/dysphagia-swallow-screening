"""SENTETİK veri: yalnızca kodun uçtan uca çalıştığını test etmek için. Klinik anlamı yoktur."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

FS, AFS = 100, 16000


def make(out, n_subjects=30, seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out)
    (out / "rec").mkdir(parents=True, exist_ok=True)
    man, part = [], []
    tasks = ["IDDSI_4", "IDDSI_2", "IDDSI_0", "cough", "speech_1", "vowel_a"]
    for s in range(n_subjects):
        dys = int(s % 3 == 0)
        part.append({"subject_id": f"S{s:03d}", "dysphagia": dys})
        for t in tasks:
            swallow = t.startswith("IDDSI")
            n = 5 * FS
            x = rng.normal(0, 0.05, (n, 2))
            a = rng.normal(0, 0.01, 5 * AFS)
            if swallow:
                dur = 0.8 + 0.5 * dys + rng.normal(0, 0.1)
                i = int(2 * FS)
                w = np.hanning(int(dur * FS))
                x[i:i + len(w), 0] += w
                x[i + 10:i + 10 + len(w), 1] += 0.8 * w
                a[2 * AFS:2 * AFS + 2000] += rng.normal(0, 0.05, 2000)
            else:
                x += 0.3 * np.sin(np.arange(n) / 7)[:, None] * rng.random()
                a += 0.03 * np.sin(np.arange(len(a)) * 0.05)
            sp = out / "rec" / f"S{s:03d}_{t}"
            with open(f"{sp}.jsonl", "w") as f:
                for k in range(n):
                    f.write(json.dumps({"t": k / FS, "ch1": x[k, 0], "ch2": x[k, 1]}) + "\n")
            wavfile.write(f"{sp}.wav", AFS, (np.clip(a, -1, 1) * 32767).astype(np.int16))
            man.append({"subject_id": f"S{s:03d}", "trial_id": f"S{s:03d}_{t}", "task": t,
                        "strain_path": f"rec/S{s:03d}_{t}.jsonl", "audio_path": f"rec/S{s:03d}_{t}.wav"})
    pd.DataFrame(man).to_csv(out / "trial_manifest.csv", index=False)
    pd.DataFrame(part).to_csv(out / "participant_metadata.csv", index=False)
