import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config
from src.exceptions import ModelError
from src.features import build_preprocessor
from src.logger import get_logger

logger = get_logger(__name__)


def build_models() -> dict[str, Pipeline]:
    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=config.LOGREG_MAX_ITER,
            solver="liblinear",
            random_state=config.RANDOM_SEED,
        ),
        "Logistic Regression (Balanced)": LogisticRegression(
            max_iter=config.LOGREG_MAX_ITER,
            solver="liblinear",
            class_weight="balanced",
            random_state=config.RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=config.RF_N_ESTIMATORS,
            random_state=config.RANDOM_SEED,
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=config.RF_N_ESTIMATORS,
            class_weight="balanced",
            random_state=config.RANDOM_SEED,
        ),
    }

    return {
        name: Pipeline(
            [("preprocessor", build_preprocessor()), ("classifier", classifier)]
        )
        for name, classifier in classifiers.items()
    }


def train_models(
    X_train: pd.DataFrame, y_train: pd.Series
) -> dict[str, Pipeline]:
    models = build_models()
    for name, model in models.items():
        logger.info("Training: %s", name)
        model.fit(X_train, y_train)
    return models


def save_model(model: Pipeline, path=config.MODEL_FILE) -> None:
    path.parent.mkdir(exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved model to %s", path)


def load_model(path=config.MODEL_FILE) -> Pipeline:
    if not path.exists():
        raise ModelError(f"Saved model not found: {path}. Run the pipeline first.")
    return joblib.load(path)