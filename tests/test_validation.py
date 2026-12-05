import pandas as pd
import pytest

from src.exceptions import DataValidationError
from src.validation import validate_dataframe


def test_valid_data_has_no_warnings(sample_df):
    assert validate_dataframe(sample_df) == []


def test_missing_column_raises(sample_df):
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_dataframe(sample_df.drop(columns=["OverTime"]))


def test_text_in_numeric_column_raises(sample_df):
    broken = sample_df.copy()
    broken["MonthlyIncome"] = broken["MonthlyIncome"].astype(str)
    broken.loc[0, "MonthlyIncome"] = "thirty"
    with pytest.raises(DataValidationError, match="should be numeric"):
        validate_dataframe(broken)


def test_invalid_target_value_raises(sample_df):
    broken = sample_df.copy()
    broken.loc[0, "Attrition"] = "Maybe"
    with pytest.raises(DataValidationError, match="Unexpected values"):
        validate_dataframe(broken)


def test_duplicate_rows_give_warning(sample_df):
    duplicated = pd.concat([sample_df, sample_df.iloc[[0]]], ignore_index=True)
    warnings = validate_dataframe(duplicated)
    assert any("duplicate" in message for message in warnings)


def test_inconsistent_tenure_gives_warning(sample_df):
    broken = sample_df.copy()
    broken.loc[0, "YearsInCurrentRole"] = 20
    warnings = validate_dataframe(broken)
    assert any("YearsInCurrentRole" in message for message in warnings)


def test_missing_values_give_warning(sample_df):
    broken = sample_df.copy()
    broken.loc[0, "MonthlyIncome"] = None
    warnings = validate_dataframe(broken)
    assert any("Missing values" in message for message in warnings)


def test_target_not_required_for_uploads(sample_df):
    uploaded = sample_df.drop(columns=["Attrition"])
    assert validate_dataframe(uploaded, require_target=False) == []