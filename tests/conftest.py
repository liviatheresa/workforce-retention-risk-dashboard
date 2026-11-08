import pandas as pd
import pytest

from src.models import build_models


def make_row(i):
    return {
        "Age": 25 + i,
        "BusinessTravel": "Travel_Rarely",
        "DailyRate": 800 + i,
        "Department": "Sales",
        "DistanceFromHome": 5,
        "Education": 3,
        "EducationField": "Marketing",
        "EnvironmentSatisfaction": 3,
        "Gender": "Male",
        "HourlyRate": 60,
        "JobInvolvement": 3,
        "JobLevel": 2,
        "JobRole": "Sales Executive",
        "JobSatisfaction": 3,
        "MaritalStatus": "Single",
        "MonthlyIncome": 5000 + i * 100,
        "MonthlyRate": 15000,
        "NumCompaniesWorked": 2,
        "OverTime": "Yes" if i % 2 == 0 else "No",
        "PercentSalaryHike": 12,
        "PerformanceRating": 3,
        "RelationshipSatisfaction": 3,
        "StockOptionLevel": 1,
        "TotalWorkingYears": 8,
        "TrainingTimesLastYear": 2,
        "WorkLifeBalance": 3,
        "YearsAtCompany": 5,
        "YearsInCurrentRole": 3,
        "YearsSinceLastPromotion": 1,
        "YearsWithCurrManager": 2,
        "Attrition": "Yes" if i % 4 == 0 else "No",
    }


@pytest.fixture
def sample_df():
    return pd.DataFrame([make_row(i) for i in range(20)])


@pytest.fixture
def trained_model(sample_df):
    from src.cleaning import clean_data
    from src import config

    cleaned = clean_data(sample_df)
    model = build_models()["Logistic Regression"]
    model.fit(cleaned[config.FEATURE_COLUMNS], cleaned[config.TARGET_COLUMN])
    return model