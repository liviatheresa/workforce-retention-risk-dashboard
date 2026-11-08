# ANCHOR: Workforce Retention Risk Application 

## Problem statement

An organization wants to understand which employees and which working conditions are associated with people leaving, so that HR can start supportive retention conversations earlier. StayWise scores employees by estimated attrition risk and shows where in the workforce the risk is concentrated.

## Objective

Take an employee data file and produce, for each employee, an estimated probability of leaving, a risk level (Low, Medium, High) and the main factors behind that estimate. Present the results in a local dashboard that HR can filter, explore and export.

## Proposed solution

A Python project with two parts:

1. A pipeline (`python -m src.main`) that loads, validates and cleans the data, trains and compares four models, and saves the final model, the evaluation tables and a demo file.
2. A Streamlit dashboard (`streamlit run app.py`) that loads the saved model, accepts an uploaded CSV, validates it, scores every employee and shows risk segments, hotspots by role and department, a ranked list of flagged employees and a lookup for a single employee.

The dashboard contains no machine learning logic. It only calls the scoring code in `src/predict.py`.

![StayWise dashboard](outputs/dashboard.png)

## Who this is for

- **HR analysts (main users):** review where risk is concentrated and prepare retention plans.
- **Management:** see which roles and conditions carry the most risk.
- **Employees** never see the tool but are affected by it, which is why the dashboard states that scores are estimates and must not be used for promotion, pay or dismissal decisions.

## Dashboard features

- CSV upload with validation and clear error messages for bad files
- Risk segments (Low, Medium, High) with counts
- Hotspots: average risk by job role, department and overtime
- Filters by department, job role and overtime
- Risk threshold slider that controls who is flagged
- Ranked list of flagged employees with their main risk drivers, with download as CSV
- Employee lookup: type an employee number to see that person's risk estimate, risk level, how they compare with the rest of the workforce and their main risk drivers
- A responsible-use notice at the top of the dashboard

## Data source

IBM HR Analytics Employee Attrition & Performance dataset, published by IBM for data science education and available on Kaggle:
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

- 1,470 employee records, 35 columns.
- Target: `Attrition` (Yes/No). 237 employees (16.1%) left.
- The dataset is synthetic. Follow the usage terms on the Kaggle page.

**Why this dataset:** it matches the problem directly, has a clear binary outcome, mixes numeric and categorical features (role, overtime, travel, satisfaction, tenure, pay) and is small enough to work with quickly.

## Exploratory analysis

The exploratory analysis is in `eda_notebook.ipynb`, with plots in `outputs/eda/`. It checked missing values, duplicates, logical consistency between tenure columns, outliers (IQR), the target balance, and attrition by overtime, travel, job role, marital status, satisfaction, income, age and tenure. The main pattern was that attrition is much higher among employees who work overtime, and the effect differs strongly by job role. These are patterns in the data, not proof of cause.

## Project structure

```
project/
├── app.py                  Streamlit dashboard
├── requirements.txt
├── .gitignore
├── README.md
├── research_notes.md
├── eda_notebook.ipynb      exploratory analysis
├── src/
│   ├── config.py           paths, settings, column lists
│   ├── logger.py           logging to screen and logs/pipeline.log
│   ├── exceptions.py       custom error types
│   ├── data_loader.py      safe CSV loading
│   ├── validation.py       data checks
│   ├── cleaning.py         column selection, duplicates, target encoding
│   ├── features.py         preprocessing and train/test split
│   ├── models.py           build, train, save and load models
│   ├── evaluate.py         metrics, comparison, feature importance
│   ├── predict.py          scoring, risk levels, risk drivers, employee lookup
│   └── main.py             runs the full pipeline
├── tests/                  35 pytest tests
├── data/                   employee.csv, demo_upload.csv
├── models/                 attrition_model.joblib
├── outputs/                model_comparison.csv, feature_importance.csv, dashboard.png, eda/
└── logs/
```

## Technologies

Python 3.14, pandas, NumPy, scikit-learn, joblib, Streamlit, pytest, matplotlib and seaborn (EDA notebook only).

## Setup

```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Mac or Linux, activate with `source venv/bin/activate`. The dataset must be at `data/employee.csv`.

## How to run

Train the models and generate all outputs:

```
python -m src.main
```

Start the dashboard (opens at http://localhost:8501):

```
streamlit run app.py
```

In the sidebar, upload a CSV or tick "Use demo file". The demo file contains the 294 held-out test employees without the Attrition column, so the demo does not score data the model trained on. In the Employee lookup tab, try employee number 478.

## How to run the tests

```
python -m pytest -q
```

Expected result: `35 passed`.

## Data workflow

1. **Loading** (`data_loader.py`): checks that the file exists, is a CSV and has rows. Each failure raises a specific `DataLoadError`.
2. **Validation** (`validation.py`): raises an error for missing columns, text in numeric columns and unexpected target values. It logs warnings for missing values, duplicate rows, and tenure columns that exceed `YearsAtCompany`. The real dataset passes with no warnings.
3. **Cleaning** (`cleaning.py`): keeps the 30 model features, removes duplicates and incomplete rows, and converts Attrition to 1 (left) and 0 (stayed). `EmployeeCount`, `StandardHours` and `Over18` are dropped because they hold one value for every employee, and `EmployeeNumber` is dropped because it is only an ID. The dashboard keeps it only to label results.
4. **Features** (`features.py`): the 7 text columns are one-hot encoded with the first category dropped to avoid redundant columns, and the 23 numeric columns are standardised. Both steps are inside a scikit-learn pipeline, so they are learned from training data only, which prevents test data leaking into preprocessing. The satisfaction scales (1 to 4) are treated as numbers, which is a simplification.
5. **Split:** 80% training, 20% test, stratified so both sets keep about 16% leavers, with a fixed random seed for reproducibility.

## Models and results

Four models were trained on the same split: logistic regression and random forest, each with and without balanced class weights. Results on the 294 held-out employees, where "Left" is the class of interest:

| Model | Accuracy | Precision (Left) | Recall (Left) | F1 (Left) | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.864 | 0.640 | 0.340 | 0.444 | 0.801 |
| Logistic Regression (Balanced) | 0.762 | 0.368 | 0.681 | 0.478 | 0.799 |
| Random Forest | 0.830 | 0.364 | 0.085 | 0.138 | 0.804 |
| Random Forest (Balanced) | 0.827 | 0.429 | 0.255 | 0.320 | 0.784 |

Confusion matrix for the final model:

| | Predicted Stayed | Predicted Left |
| --- | --- | --- |
| Actual Stayed | 238 | 9 |
| Actual Left | 31 | 16 |

**Reading the results**

- About 84% of employees stayed, so a model that always predicts "Stayed" scores about 84% accuracy. Accuracy alone is therefore misleading, and recall and precision for the Left class matter more.
- The four models have similar ROC AUC (0.78 to 0.80). ROC AUC measures how well a model ranks employees by risk without depending on a cut-off. Random Forest's low recall at the default 50% cut-off therefore reflects how it uses that cut-off, not an inability to rank risk.

**Final model: logistic regression (without class weights).** Its ranking quality matches the others, its probabilities are not inflated by class weighting, and its coefficients let the dashboard show the factors behind each score. The precision/recall trade-off is controlled by the dashboard's risk slider instead of by class weights. The balanced version has higher recall and F1 and is a reasonable alternative if catching more leavers matters more than avoiding false alarms.

**Strongest coefficients in the final model** (`outputs/feature_importance.csv`):

| Feature | Coefficient |
| --- | --- |
| OverTime_Yes | +1.728 |
| BusinessTravel_Travel_Frequently | +1.274 |
| JobRole_Laboratory Technician | +1.204 |
| Department_Research & Development | -1.297 |
| EducationField_Other | -1.125 |
| JobRole_Research Director | -0.895 |
| EducationField_Medical | -0.744 |

Overtime and frequent travel increase estimated risk, which agrees with the exploratory analysis. Coefficients for encoded categories are relative to the dropped baseline category (the first alphabetically, for example Human Resources for Department), and correlated features such as department and job role share effects, so individual category coefficients should be read with caution.

**Dashboard risk levels:** Low below 20%, Medium from 20% to 50%, High at 50% or more. These cut-offs were chosen by judgement, not tuned. On the demo file they give 221 Low, 48 Medium and 25 High employees.

## Engineering decisions

- **Modules with one job each,** so each stage can be tested and changed on its own.
- **One configuration file,** so paths, seeds and column lists are defined once.
- **Custom exceptions and validation,** so bad files fail with a clear message instead of a traceback, in both the pipeline and the dashboard.
- **Logging** to the screen and to `logs/pipeline.log`, so a run can be reviewed afterwards.
- **A single saved pipeline** (preprocessing plus classifier), so uploaded files are encoded exactly like the training data.
- **No machine learning code in `app.py`,** keeping the interface separate from the logic. The employee lookup logic lives in `predict.py` and is tested there.
- **35 tests** covering loading errors, validation, cleaning, the split (sizes, no overlap, class balance, reproducibility), model saving and loading, scoring and the employee lookup.
- Classes and advanced Python features were not used where plain functions were enough.

## Limitations

- The data is synthetic and unusually clean, so results do not represent real workforce behaviour. This is a working prototype.
- It is a single snapshot with no time dimension, so it cannot show how factors changed before someone left.
- Only 237 employees left, and 47 are in the test set, so the metrics are noisy. A recall of 0.34 means 16 of 47 leavers were found.
- The model has moderate predictive power, so scores suit flagging relative risk, not confident judgements about individuals.
- Top risk drivers describe what the model uses, not what causes someone to leave. Patterns in the data do not prove causation.
- Satisfaction scores are self-reported and subjective.
- Risk cut-offs are not tuned, and the pay-rate columns (`DailyRate`, `HourlyRate`, `MonthlyRate`) were kept without testing whether they help.
- Uploaded files must contain the same columns as the training data. A real company file would need column mapping first.
- The dashboard re-scores the uploaded file each time a control changes, which is fine at this size but would need caching for large files.
- The dashboard screens themselves have no automated tests, only manual checks, including uploading bad files.
- A score about a named person is sensitive. The tool is a prototype with no access control, so it is not suitable for real employee data as it stands.
- No fairness audit has been done.

## Future improvements

- Tune the decision threshold and risk cut-offs using cross-validation and a cost-based criterion.
- Hyperparameter search and probability calibration.
- A fairness check of scores across gender and age groups.
- Column mapping so companies can upload files with different column names.
- A group-level what-if view, for example the effect of reducing overtime in one role, presented as association, not cause.
- An estimate of the cost of attrition for the high-risk group.
- Caching the scoring step in the dashboard.
- Access control before any use with real employee data.

