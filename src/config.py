from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_FILE = DATA_DIR / "employee.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

RANDOM_SEED = 42
TEST_SIZE = 0.2

TARGET_COLUMN = "Attrition"
COLUMNS_TO_DROP = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]
TARGET_MAPPING = {"No": 0, "Yes": 1}

# Attributes that must not drive scores about people. They stay in the raw
# file so the dashboard's fairness view can compare scores across groups, but
# the model never sees them unless this switch is turned on (for comparison only).
PROTECTED_COLUMNS = ["Age", "Gender", "MaritalStatus"]
USE_PROTECTED_FEATURES = False

# Columns carried into the scored table so the dashboard can show context
# (cost estimates, hotspots). They are already model inputs.
CONTEXT_COLUMNS = [
    "BusinessTravel", "MonthlyIncome", "PerformanceRating", "YearsSinceLastPromotion",
]

_CANDIDATE_CATEGORICAL_COLUMNS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

_CANDIDATE_FEATURE_COLUMNS = [
    "Age", "BusinessTravel", "DailyRate", "Department", "DistanceFromHome",
    "Education", "EducationField", "EnvironmentSatisfaction", "Gender",
    "HourlyRate", "JobInvolvement", "JobLevel", "JobRole", "JobSatisfaction",
    "MaritalStatus", "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked",
    "OverTime", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
]



def _allowed(columns):
    return [c for c in columns if USE_PROTECTED_FEATURES or c not in PROTECTED_COLUMNS]


CATEGORICAL_COLUMNS = _allowed(_CANDIDATE_CATEGORICAL_COLUMNS)
FEATURE_COLUMNS = _allowed(_CANDIDATE_FEATURE_COLUMNS)
NUMERIC_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]

CROSS_VALIDATION_FOLDS = 5
CROSS_VALIDATION_FILE = OUTPUTS_DIR / "cross_validation.csv"

LOGREG_MAX_ITER = 1000
RF_N_ESTIMATORS = 200
MODEL_FILE = MODELS_DIR / "attrition_model.joblib"
MODEL_COMPARISON_FILE = OUTPUTS_DIR / "model_comparison.csv"

FINAL_MODEL_NAME = "Logistic Regression"
FEATURE_IMPORTANCE_FILE = OUTPUTS_DIR / "feature_importance.csv"
DEMO_FILE = DATA_DIR / "demo_upload.csv"
MEDIUM_RISK_THRESHOLD = 0.20
HIGH_RISK_THRESHOLD = 0.50