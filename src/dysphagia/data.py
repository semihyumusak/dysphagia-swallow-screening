import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.io import wavfile


def load_schema(path):
    return yaml.safe_load(open(path))


def inspect(data_dir):
    d = Path(data_dir)
    for f in sorted(d.rglob("*")):
        if f.is_file() and f.suffix in {".csv"}:
            df = pd.read_csv(f, nrows=5)
            print(f"\n== {f.relative_to(d)} ==\n{df.to_string()}")
    jl = next(d.rglob("*.jsonl"), None)
    if jl:
        print(f"\n== {jl.relative_to(d)} (ilk satır) ==\n{open(jl).readline()[:500]}")
    js = next((f for f in d.rglob("*.json") if "event" not in f.name), None)
    if js:
        print(f"\n== {js.relative_to(d)} ==\n{open(js).read()[:800]}")


def load_tables(data_dir, schema):
    d = Path(data_dir)
    man = pd.read_csv(d / schema["manifest"])
    part = pd.read_csv(d / schema["participants"])
    c, pc = schema["columns"], schema["participant_columns"]
    man = man.rename(columns={v: k for k, v in c.items()})
    part = part.rename(columns={v: k for k, v in pc.items()})
    part["dysphagia"] = part["dysphagia"].map(
        lambda x: 1 if str(x).strip().lower() in {"1", "yes", "true", "y", "dysphagia"} else 0)
    return man, part


def load_strain(path, sj):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    x = np.array([[r[k] for k in sj["channel_keys"]] for r in rows], float)
    return x, float(sj["fs_hz"])


def load_audio(path):
    fs, x = wavfile.read(path)
    x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(1)
    return x / 32768.0, float(fs)
