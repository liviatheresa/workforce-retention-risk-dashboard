import pandas as pd

from src import config
from src.exceptions import DataValidationError
from src.logger import get_logger

logger = get_logger(__name__)

VALID_TARGET_VALUES = {"Yes", "No"}

TENURE_SUBSET_COLUMNS = [
    "YearsInCurrentRole",
    "YearsWithCurrManager",
    "YearsSinceLastPromotion",
]


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> list[str]:
    required = list(config.FEATURE_COLUMNS)
    if require_target:
        required.append(config.TARGET_COLUMN)

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")

    not_numeric = [
        col
        for col in config.NUMERIC_COLUMNS
        if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if not_numeric:
        raise DataValidationError(
            f"Columns should be numeric but are not: {not_numeric}"
        )

    if require_target:
        found = set(df[config.TARGET_COLUMN].dropna().unique())
        unexpected = found - VALID_TARGET_VALUES
        if unexpected:
            raise DataValidationError(
                f"Unexpected values in {config.TARGET_COLUMN}: {sorted(unexpected)}"
            )

    warnings: list[str] = []

    null_counts = df[required].isnull().sum()
    null_counts = null_counts[null_counts > 0]
    if not null_counts.empty:
        warnings.append(f"Missing values found: {null_counts.to_dict()}")

    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        warnings.append(f"{duplicate_count} duplicate rows found")

    for col in TENURE_SUBSET_COLUMNS:
        bad_rows = int((df[col] > df["YearsAtCompany"]).sum())
        if bad_rows > 0:
            warnings.append(
                f"{bad_rows} rows where {col} is greater than YearsAtCompany"
            )

    for message in warnings:
        logger.warning(message)

    if not warnings:
        logger.info("Validation passed with no warnings (%d rows checked)", len(df))

    return warnings