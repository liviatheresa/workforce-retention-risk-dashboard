import pandas as pd
from sklearn.pipeline import Pipeline

from src import config
from src.cleaning import clean_data
from src.logger import get_logger
from src.validation import validate_dataframe

logger = get_logger(__name__)


def assign_risk_level(probability: float) -> str:
    if probability >= config.HIGH_RISK_THRESHOLD:
        return "High"
    if probability >= config.MEDIUM_RISK_THRESHOLD:
        return "Medium"
    return "Low"


def compute_contributions(model: Pipeline, features: pd.DataFrame) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    transformed = preprocessor.transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    names = [name.split("__", 1)[1] for name in preprocessor.get_feature_names_out()]
    return pd.DataFrame(
        transformed * classifier.coef_[0], columns=names, index=features.index
    )


def top_risk_drivers(contributions: pd.DataFrame, count: int = 3) -> pd.Series:
    def drivers(row: pd.Series) -> str:
        top = row[row > 0].nlargest(count)
        return ", ".join(top.index)

    return contributions.apply(drivers, axis=1)


def score_employees(raw: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    validate_dataframe(raw, require_target=False)
    cleaned = clean_data(raw)
    features = cleaned[config.FEATURE_COLUMNS]

    probabilities = model.predict_proba(features)[:, 1]
    contributions = compute_contributions(model, features)

    result = pd.DataFrame(index=features.index)
    if "EmployeeNumber" in raw.columns:
        result["EmployeeNumber"] = raw.loc[features.index, "EmployeeNumber"]
    else:
        result["Row"] = features.index + 1
    result["Department"] = features["Department"]
    result["JobRole"] = features["JobRole"]
    result["OverTime"] = features["OverTime"]
    for column in config.CONTEXT_COLUMNS:
        result[column] = features[column]
    result["RiskProbability"] = probabilities.round(3)
    result["RiskLevel"] = [assign_risk_level(p) for p in probabilities]
    result["TopRiskDrivers"] = top_risk_drivers(contributions)

    # Protected attributes are attached only for the dashboard's fairness view.
    # They are read from the raw file and never used as model input.
    for column in config.PROTECTED_COLUMNS:
        if column in raw.columns:
            result[column] = raw.loc[features.index, column]

    logger.info("Scored %d employees", len(result))
    return result.sort_values("RiskProbability", ascending=False).reset_index(drop=True)

def identifier_column(scored: pd.DataFrame) -> str:
    return "EmployeeNumber" if "EmployeeNumber" in scored.columns else "Row"


def get_employee_record(scored: pd.DataFrame, identifier) -> dict:
    column = identifier_column(scored)
    matches = scored[scored[column] == identifier]
    if matches.empty:
        raise ValueError(f"Employee not found: {identifier}")

    record = matches.iloc[0].to_dict()
    record["RiskPercentile"] = float(
        (scored["RiskProbability"] < record["RiskProbability"]).mean()
    )
    record["CompanyAverageRisk"] = float(scored["RiskProbability"].mean())
    return record