import pytest

from src.exceptions import DataValidationError
from src.predict import assign_risk_level, score_employees


def test_risk_level_boundaries():
    assert assign_risk_level(0.05) == "Low"
    assert assign_risk_level(0.20) == "Medium"
    assert assign_risk_level(0.49) == "Medium"
    assert assign_risk_level(0.50) == "High"
    assert assign_risk_level(0.99) == "High"


def test_scoring_returns_expected_columns(trained_model, sample_df):
    uploaded = sample_df.drop(columns=["Attrition"])
    result = score_employees(uploaded, trained_model)
    for column in ["RiskProbability", "RiskLevel", "TopRiskDrivers", "Department"]:
        assert column in result.columns
    assert len(result) == len(uploaded)


def test_probabilities_are_valid_and_sorted(trained_model, sample_df):
    uploaded = sample_df.drop(columns=["Attrition"])
    result = score_employees(uploaded, trained_model)
    probabilities = result["RiskProbability"]
    assert probabilities.between(0, 1).all()
    assert probabilities.is_monotonic_decreasing


def test_levels_are_only_known_values(trained_model, sample_df):
    uploaded = sample_df.drop(columns=["Attrition"])
    result = score_employees(uploaded, trained_model)
    assert set(result["RiskLevel"]).issubset({"Low", "Medium", "High"})


def test_scoring_rejects_missing_columns(trained_model, sample_df):
    uploaded = sample_df.drop(columns=["Attrition", "OverTime"])
    with pytest.raises(DataValidationError):
        score_employees(uploaded, trained_model)