import io

import pandas as pd
import pytest

from src.exceptions import DataValidationError
from src.file_io import read_table, to_excel_bytes


def named(data: bytes, name: str) -> io.BytesIO:
    buffer = io.BytesIO(data)
    buffer.name = name
    return buffer


def sample() -> pd.DataFrame:
    return pd.DataFrame({"EmployeeNumber": [1, 2], "Department": ["Sales", "R&D"], "MonthlyIncome": [5000, 6000]})


def test_excel_round_trip_keeps_data():
    result = read_table(named(to_excel_bytes(sample()), "staff.xlsx"))
    pd.testing.assert_frame_equal(result, sample())


def test_csv_still_works():
    data = sample().to_csv(index=False).encode("utf-8")
    pd.testing.assert_frame_equal(read_table(named(data, "staff.csv")), sample())


def test_broken_excel_gives_clear_error():
    with pytest.raises(DataValidationError, match="Excel"):
        read_table(named(b"this is not a real workbook", "bad.xlsx"))


def test_broken_csv_and_empty_files_give_clear_errors():
    with pytest.raises(DataValidationError):
        read_table(named(b"", "empty.csv"))
    with pytest.raises(DataValidationError, match="no data rows"):
        read_table(named(b"a,b\n", "header_only.csv"))


def test_excel_with_only_headers_is_rejected():
    empty = pd.DataFrame(columns=["a", "b"])
    with pytest.raises(DataValidationError, match="no data rows"):
        read_table(named(to_excel_bytes(empty), "headers.xlsx"))


def test_reads_from_a_path(tmp_path):
    path = tmp_path / "staff.xlsx"
    path.write_bytes(to_excel_bytes(sample()))
    pd.testing.assert_frame_equal(read_table(path), sample())
