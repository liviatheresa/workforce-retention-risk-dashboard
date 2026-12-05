"""Protected attributes must not influence scores, but must stay available for fairness checks."""
import numpy as np
import pandas as pd

from src import config
from src.models import build_models
from src.predict import score_employees


def make_raw(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    choices = {
        "BusinessTravel": ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
        "Department": ["Sales", "Research & Development", "Human Resources"],
        "EducationField": ["Life Sciences", "Medical", "Other"],
        "JobRole": ["Sales Executive", "Laboratory Technician", "Manager"],
        "OverTime": ["Yes", "No"],
        "Gender": ["Male", "Female"],
        "MaritalStatus": ["Single", "Married", "Divorced"],
    }
    data = {}
    for column in config.FEATURE_COLUMNS + config.PROTECTED_COLUMNS:
        if column in choices:
            data[column] = rng.choice(choices[column], n)
        else:
            data[column] = rng.integers(1, 40, n)
    data["Attrition"] = rng.choice(["Yes", "No"], n, p=[0.2, 0.8])
    data["EmployeeNumber"] = np.arange(1, n + 1)
    return pd.DataFrame(data)


def fitted_model(raw: pd.DataFrame):
    y = (raw["Attrition"] == "Yes").astype(int)
    model = build_models()["Logistic Regression"]
    model.fit(raw[config.FEATURE_COLUMNS], y)
    return model


def test_protected_columns_are_not_model_inputs():
    assert not set(config.PROTECTED_COLUMNS) & set(config.FEATURE_COLUMNS)
    assert not set(config.PROTECTED_COLUMNS) & set(config.CATEGORICAL_COLUMNS)
    assert not set(config.PROTECTED_COLUMNS) & set(config.NUMERIC_COLUMNS)


def test_model_feature_names_contain_no_protected_attribute():
    model = fitted_model(make_raw())
    names = model.named_steps["preprocessor"].get_feature_names_out()
    for protected in config.PROTECTED_COLUMNS:
        assert not any(protected in name for name in names)


def test_changing_protected_values_does_not_change_scores():
    raw = make_raw()
    model = fitted_model(raw)
    before = score_employees(raw, model).set_index("EmployeeNumber")["RiskProbability"]

    changed = raw.copy()
    changed["Gender"] = "Female"
    changed["MaritalStatus"] = "Single"
    changed["Age"] = 25
    after = score_employees(changed, model).set_index("EmployeeNumber")["RiskProbability"]

    assert before.sort_index().equals(after.sort_index())


def test_scored_table_carries_context_and_protected_columns_for_the_dashboard():
    raw = make_raw()
    scored = score_employees(raw, fitted_model(raw))
    for column in config.CONTEXT_COLUMNS + config.PROTECTED_COLUMNS:
        assert column in scored.columns


def test_scoring_works_when_file_has_no_protected_columns():
    raw = make_raw()
    model = fitted_model(raw)
    scored = score_employees(raw.drop(columns=config.PROTECTED_COLUMNS), model)
    assert len(scored) == len(raw)
    assert not set(config.PROTECTED_COLUMNS) & set(scored.columns)
