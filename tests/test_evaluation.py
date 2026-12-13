import pandas as pd

from digest.evaluation import write_pool_sample


def test_write_pool_sample_merges_with_existing(tmp_path):
    path = tmp_path / "pool_author_sample.csv"
    first = pd.DataFrame({"id": ["1", "2"], "day": ["d", "d"], "title": ["a", "b"], "x": [0, 0]})
    assert write_pool_sample(first, path) == 2
    second = pd.DataFrame({"id": ["2", "3"], "day": ["d", "d"], "title": ["b", "c"], "x": [0, 0]})
    assert write_pool_sample(second, path) == 3
    saved = pd.read_csv(path, dtype={"id": str})
    assert saved["id"].tolist() == ["1", "2", "3"]
    assert list(saved.columns) == ["id", "day", "title"]
