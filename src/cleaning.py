"""Clean a validated DataFrame so it is ready for feature preparation."""

import pandas as pd

from src import config
from src.logger import get_logger

logger = get_logger(__name__)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Keep model columns, drop duplicates and incomplete rows, encode the target.

    Works for training data (has Attrition) and for uploaded files (does not).
    """
    has_target = config.TARGET_COLUMN in df.columns

    # Keep only the columns the model uses (this also removes the
    # constant/ID columns and anything unexpected in an uploaded file)
    keep = list(config.FEATURE_COLUMNS)
    if has_target:
        keep.append(config.TARGET_COLUMN)

    ignored = [col for col in df.columns if col not in keep]
    if ignored:
        logger.info("Ignoring columns not used by the model: %s", ignored)

    cleaned = df[keep].copy()

    # Remove duplicate rows and rows with missing values
    rows_before = len(cleaned)
    cleaned = cleaned.drop_duplicates().dropna()
    rows_removed = rows_before - len(cleaned)
    if rows_removed > 0:
        logger.warning("Removed %d duplicate or incomplete rows", rows_removed)

    # Convert the target from Yes/No to 1/0 (1 = left)
    if has_target:
        cleaned[config.TARGET_COLUMN] = cleaned[config.TARGET_COLUMN].map(
            config.TARGET_MAPPING
        )
        if cleaned[config.TARGET_COLUMN].isnull().any():
            raise ValueError("Target column contains values that could not be mapped")
        cleaned[config.TARGET_COLUMN] = cleaned[config.TARGET_COLUMN].astype(int)

    logger.info("Cleaning finished: %d rows, %d columns", cleaned.shape[0], cleaned.shape[1])
    return cleaned