import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src import config
from src.logger import get_logger

logger = get_logger(__name__)


def evaluate_model(
    model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float]:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision (Left)": precision_score(y_test, predictions, zero_division=0),
        "Recall (Left)": recall_score(y_test, predictions),
        "F1 (Left)": f1_score(y_test, predictions),
        "ROC AUC": roc_auc_score(y_test, probabilities),
    }


def compare_models(
    models: dict[str, Pipeline], X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    results = {name: evaluate_model(model, X_test, y_test) for name, model in models.items()}
    table = pd.DataFrame(results).T.round(3)

    config.OUTPUTS_DIR.mkdir(exist_ok=True)
    table.to_csv(config.MODEL_COMPARISON_FILE)
    logger.info("Saved model comparison to %s", config.MODEL_COMPARISON_FILE)
    return table


def confusion_matrix_table(
    model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    matrix = confusion_matrix(y_test, model.predict(X_test))
    labels = ["Stayed", "Left"]
    return pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in labels],
        columns=[f"Predicted {label}" for label in labels],
    )


def feature_importance_table(model: Pipeline) -> pd.DataFrame:
    names = model.named_steps["preprocessor"].get_feature_names_out()
    names = [name.split("__", 1)[1] for name in names]
    coefficients = model.named_steps["classifier"].coef_[0]
    table = pd.DataFrame({"Feature": names, "Coefficient": coefficients.round(3)})
    order = table["Coefficient"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)


def cross_validate_models(
    models: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series
) -> pd.DataFrame:
    """Stratified k-fold results (mean and standard deviation) for each model.

    The single 80/20 split has only 47 leavers in its test set, so these
    numbers show how much the metrics move from split to split.
    """
    folds = StratifiedKFold(
        n_splits=config.CROSS_VALIDATION_FOLDS,
        shuffle=True,
        random_state=config.RANDOM_SEED,
    )
    scoring = {"ROC AUC": "roc_auc", "Precision (Left)": "precision", "Recall (Left)": "recall"}
    rows = {}
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=folds, scoring=scoring)
        row = {}
        for label in scoring:
            values = scores[f"test_{label}"]
            row[f"{label} mean"] = values.mean()
            row[f"{label} std"] = values.std()
        rows[name] = row
    table = pd.DataFrame(rows).T.round(3)

    config.OUTPUTS_DIR.mkdir(exist_ok=True)
    table.to_csv(config.CROSS_VALIDATION_FILE)
    logger.info("Saved cross-validation results to %s", config.CROSS_VALIDATION_FILE)
    return table
