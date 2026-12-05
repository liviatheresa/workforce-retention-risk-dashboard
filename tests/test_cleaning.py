import pandas as pd
from src import config
from src.cleaning import clean_data


def test_target_becomes_integers(sample_df):
    cleaned = clean_data(sample_df)
    assert set(cleaned[config.TARGET_COLUMN].unique()) == {0, 1}
    assert cleaned[config.TARGET_COLUMN].dtype.kind == "i"


def test_extra_columns_are_removed(sample_df):
    extra = sample_df.copy()
    extra["EmployeeNumber"] = range(len(extra))
    extra["Over18"] = "Y"
    cleaned = clean_data(extra)
    assert "EmployeeNumber" not in cleaned.columns
    assert "Over18" not in cleaned.columns


def test_rows_with_missing_values_are_removed(sample_df):
    broken = sample_df.copy()
    broken.loc[0, "MonthlyIncome"] = None
    assert len(clean_data(broken)) == len(sample_df) - 1


def test_duplicate_rows_are_removed(sample_df):
    duplicated = pd.concat([sample_df, sample_df.iloc[[0]]], ignore_index=True)
    assert len(clean_data(duplicated)) == len(sample_df)


def test_works_without_target(sample_df):
    uploaded = sample_df.drop(columns=["Attrition"])
    cleaned = clean_data(uploaded)
    assert config.TARGET_COLUMN not in cleaned.columns
    assert len(cleaned) == len(sample_df)