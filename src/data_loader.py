from pathlib import Path

import pandas as pd

from src import config
from src.exceptions import DataLoadError
from src.logger import get_logger

logger = get_logger(__name__)


def load_data(path: Path = config.DATA_FILE) -> pd.DataFrame:
    if not path.exists():
        raise DataLoadError(f"Data file not found: {path}")

    if path.suffix.lower() != ".csv":
        raise DataLoadError(f"Expected a .csv file, got: {path.suffix}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as error:
        raise DataLoadError(f"File is empty: {path}") from error

    if df.empty:
        raise DataLoadError(f"File has no data rows: {path}")

    logger.info("Loaded %d rows and %d columns from %s", df.shape[0], df.shape[1], path.name)
    return df