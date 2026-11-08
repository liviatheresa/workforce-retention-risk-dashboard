import pytest

from src.data_loader import load_data
from src.exceptions import DataLoadError


def test_missing_file_raises(tmp_path):
    with pytest.raises(DataLoadError, match="not found"):
        load_data(tmp_path / "nothing.csv")


def test_wrong_extension_raises(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(DataLoadError, match="Expected a .csv"):
        load_data(path)


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(DataLoadError, match="empty"):
        load_data(path)


def test_header_only_file_raises(tmp_path):
    path = tmp_path / "header_only.csv"
    path.write_text("a,b\n")
    with pytest.raises(DataLoadError, match="no data rows"):
        load_data(path)


def test_valid_file_loads(tmp_path, sample_df):
    path = tmp_path / "good.csv"
    sample_df.to_csv(path, index=False)
    loaded = load_data(path)
    assert loaded.shape == sample_df.shape