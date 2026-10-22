import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from dysphagia import pipeline, synthetic


def test_end_to_end(tmp_path):
    synthetic.make(tmp_path / "d", n_subjects=24)
    res = pipeline.run(str(tmp_path / "d"), str(Path(__file__).parents[1] / "configs/schema.yaml"), str(tmp_path / "o"))
    assert res["n_subjects"] == 24
    assert res["A_swallow_vs_non"]["rf"]["auroc_mean"] > 0.8
