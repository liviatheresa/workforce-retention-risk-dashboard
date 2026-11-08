import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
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