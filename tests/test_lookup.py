import pytest

from src.predict import get_employee_record, identifier_column, score_employees


def make_scored(trained_model, sample_df):
    uploaded = sample_df.drop(columns=["Attrition"])
    return score_employees(uploaded, trained_model)


def test_identifier_column_falls_back_to_row(trained_model, sample_df):
    scored = make_scored(trained_model, sample_df)
    assert identifier_column(scored) == "Row"


def test_record_has_expected_fields(trained_model, sample_df):
    scored = make_scored(trained_model, sample_df)
    record = get_employee_record(scored, scored["Row"].iloc[0])
    for key in ["RiskProbability", "RiskLevel", "TopRiskDrivers", "RiskPercentile"]:
        assert key in record
    assert 0.0 <= record["RiskPercentile"] <= 1.0


def test_lowest_risk_employee_has_zero_percentile(trained_model, sample_df):
    scored = make_scored(trained_model, sample_df)
    record = get_employee_record(scored, scored["Row"].iloc[-1])
    assert record["RiskPercentile"] == 0.0


def test_unknown_employee_raises(trained_model, sample_df):
    scored = make_scored(trained_model, sample_df)
    with pytest.raises(ValueError, match="not found"):
        get_employee_record(scored, 99999)