"""Reading uploaded employee files (CSV or Excel) and writing Excel downloads.

Kept separate from the dashboard so it can be tested without Streamlit.
"""
from __future__ import annotations

import io
import zipfile

import pandas as pd

from src.exceptions import DataValidationError

EXCEL_SUFFIXES = (".xlsx", ".xlsm")


def _is_excel(source) -> bool:
    name = str(getattr(source, "name", source)).lower()
    return name.endswith(EXCEL_SUFFIXES)


def read_table(source) -> pd.DataFrame:
    """Read a CSV or Excel (.xlsx) file into a DataFrame.

    `source` can be a path or an uploaded file. For Excel files only the first
    sheet is read. Problems are raised as DataValidationError with a plain message.
    """
    if hasattr(source, "seek"):
        source.seek(0)
    excel = _is_excel(source)
    try:
        df = pd.read_excel(source, engine="openpyxl") if excel else pd.read_csv(source)
    except ImportError as error:
        raise DataValidationError(
            "Excel support needs the openpyxl package. Run: pip install openpyxl"
        ) from error
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        zipfile.BadZipFile,
        KeyError,
        ValueError,
        OSError,
    ) as error:
        kind = "an Excel (.xlsx) file" if excel else "a CSV"
        raise DataValidationError(f"The file could not be read as {kind}.") from error
    if df.empty:
        raise DataValidationError("The file has no data rows.")
    return df


def to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Flagged employees") -> bytes:
    """Return the DataFrame as the bytes of an .xlsx file."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
        sheet = writer.sheets[sheet_name[:31]]
        for column_cells in sheet.columns:
            longest = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells)
            sheet.column_dimensions[column_cells[0].column_letter].width = min(max(longest + 2, 10), 60)
        sheet.freeze_panes = "A2"
    return buffer.getvalue()
