import sys

from src import config
from src.cleaning import clean_data
from src.data_loader import load_data
from src.evaluate import (
    compare_models,
    confusion_matrix_table,
    cross_validate_models,
    feature_importance_table,
)
from src.exceptions import DataLoadError, DataValidationError
from src.features import split_data
from src.logger import get_logger
from src.models import save_model, train_models
from src.validation import validate_dataframe

logger = get_logger(__name__)


def run_pipeline() -> None:
    raw = load_data()
    validate_dataframe(raw)
    logger.info(
        "Protected attributes %s are %s model inputs",
        config.PROTECTED_COLUMNS,
        "USED as" if config.USE_PROTECTED_FEATURES else "excluded from",
    )
    cleaned = clean_data(raw)
    X_train, X_test, y_train, y_test = split_data(cleaned)

    models = train_models(X_train, y_train)
    comparison = compare_models(models, X_test, y_test)
    logger.info("Model comparison:\n%s", comparison.to_string())

    cross_validation = cross_validate_models(
        models, cleaned[config.FEATURE_COLUMNS], cleaned[config.TARGET_COLUMN]
    )
    logger.info(
        "%d-fold cross-validation:\n%s",
        config.CROSS_VALIDATION_FOLDS,
        cross_validation.to_string(),
    )

    final_model = models[config.FINAL_MODEL_NAME]
    logger.info("Final model: %s", config.FINAL_MODEL_NAME)
    logger.info(
        "Confusion matrix:\n%s",
        confusion_matrix_table(final_model, X_test, y_test).to_string(),
    )

    feature_importance_table(final_model).to_csv(
        config.FEATURE_IMPORTANCE_FILE, index=False
    )
    logger.info("Saved feature importance to %s", config.FEATURE_IMPORTANCE_FILE)

    save_model(final_model)

    demo = raw.loc[X_test.index].drop(columns=[config.TARGET_COLUMN])
    demo.to_csv(config.DEMO_FILE, index=False)
    logger.info("Saved demo upload file to %s", config.DEMO_FILE)


def main() -> int:
    try:
        run_pipeline()
    except (DataLoadError, DataValidationError) as error:
        logger.error("Pipeline stopped: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

  