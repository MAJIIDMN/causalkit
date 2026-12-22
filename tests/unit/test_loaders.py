import gzip
import hashlib

import pandas as pd
import pytest

from causalkit.core.registry import StageSpec
from causalkit.core.schema import DataSchema
from causalkit.data.load import load_data
from causalkit.data.loaders import fetch_hillstrom

SCHEMA = DataSchema(treatment="treated", outcome="y", numeric=["age"])


@pytest.fixture
def three_arms(tmp_path):
    path = tmp_path / "arms.csv"
    pd.DataFrame(
        {
            "arm": ["mens", "womens", "none"] * 4,
            "y": range(12),
            "age": range(20, 32),
        }
    ).to_csv(path, index=False)
    return path


def test_csv_picks_two_arms_and_drops_the_rest(three_arms):
    arms = {"column": "arm", "treated": "mens", "control": "none"}
    data = load_data(StageSpec(impl="csv", path=three_arms, arms=arms), SCHEMA)
    assert data.y.tolist() == [0, 2, 3, 5, 6, 8, 9, 11]
    assert data.t.tolist() == [1, 0] * 4


def test_unknown_arm_is_reported_with_the_real_names(three_arms):
    arms = {"column": "arm", "treated": "men", "control": "none"}
    with pytest.raises(ValueError, match=r"\['men'\] not found.*womens"):
        load_data(StageSpec(impl="csv", path=three_arms, arms=arms), SCHEMA)


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.csv"):
        load_data(StageSpec(impl="csv", path=tmp_path / "nope.csv"), SCHEMA)


def source(path, content: bytes, digest: str | None = None) -> tuple[str, str, str]:
    path.write_bytes(content)
    plain = gzip.decompress(content) if path.suffix == ".gz" else content
    return (
        path.as_uri(),
        digest or hashlib.sha256(content).hexdigest(),
        hashlib.sha256(plain).hexdigest(),
    )


def test_download_falls_back_to_the_next_source_when_the_hash_differs(tmp_path):
    bad = source(tmp_path / "a.csv", b"<html>moved</html>", digest="0" * 64)
    good = source(tmp_path / "b.csv.gz", gzip.compress(b"a,b\n1,2\n"))
    target = tmp_path / "cache" / "h.csv"
    assert fetch_hillstrom(target, [bad, good]).read_bytes() == b"a,b\n1,2\n"
    assert [p.name for p in target.parent.iterdir()] == ["h.csv"]


def test_nothing_is_written_when_every_source_fails(tmp_path):
    bad = source(tmp_path / "a.csv", b"x", digest="0" * 64)
    target = tmp_path / "cache" / "h.csv"
    with pytest.raises(ConnectionError, match="sha256 differs"):
        fetch_hillstrom(target, [bad])
    assert not target.exists()


def test_a_changed_cache_file_is_refused(tmp_path):
    good = source(tmp_path / "a.csv", b"a\n")
    (tmp_path / "h.csv").write_text("edited")
    with pytest.raises(ValueError, match="not the published"):
        fetch_hillstrom(tmp_path / "h.csv", [good])
