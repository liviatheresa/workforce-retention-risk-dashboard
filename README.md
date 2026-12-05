# ANCHOR: Workforce Retention Risk Application 

## Problem statement

An organization wants to understand which employees and which working conditions are associated with people leaving, so that HR can start supportive retention conversations earlier. StayWise scores employees by estimated attrition risk and shows where in the workforce the risk is concentrated.

## Objective

Take an employee data file and produce, for each employee, an estimated probability of leaving, a risk level (Low, Medium, High) and the main factors behind that estimate. Present the results in a local dashboard that HR can filter, explore and export.

## Proposed solution

A Python project with two parts:

1. A pipeline (`python -m src.main`) that loads, validates and cleans the data, trains and compares four models, and saves the final model, the evaluation tables and a demo file.
2. A Streamlit dashboard (`streamlit run app.py`) that loads the saved model, accepts an uploaded CSV, validates it, scores every employee and shows risk segments, hotspots by role and department, a ranked list of flagged employees and a lookup for a single employee.

The dashboard contains no machine learning logic. It only calls the scoring code in `src/predict.py` and the cost and playbook helpers in `src/insights.py`.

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
- Risk threshold slider that controls who is flagged (default 30%, because a missed leaver usually costs more than an extra conversation)
- **Cost of attrition:** adjustable assumptions (replacement cost as a share of annual pay) give an expected cost for the filtered group, the flagged group and the High-risk group
- **Regretted loss:** high performers (`PerformanceRating` of 4) are marked as key talent, weighted in a priority score, and can be filtered on their own
- **Action playbook:** each risk driver maps to a suggested conversation topic, and a tab shows which themes dominate among flagged employees
- Ranked list of flagged employees (sort by priority, risk or expected loss) with download as CSV. The export never includes pay or protected attributes
- Employee lookup: risk estimate, level, comparison with the workforce, main risk drivers and suggested conversation topics
- **Follow-up log:** record whether a conversation happened and whether the person stayed or left, saved to `data/action_log.csv`
- **Trend view:** upload a previous snapshot to see how average risk changed by department
- **Fairness view:** average risk and flag rates by gender, marital status and age band, with a warning when flag rates differ notably
- **Privacy controls:** groups smaller than a chosen size are hidden; optional HR and Manager passcodes (Managers see aggregate views only); every lookup, download and follow-up entry is written to `logs/audit.csv`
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
│   ├── insights.py         cost of attrition, action playbook, small-group hiding
│   └── main.py             runs the full pipeline
├── tests/                  pytest tests (pipeline, insights, protected attributes)
├── data/                   employee.csv, demo_upload.csv, action_log.csv (created by the app)
├── models/                 attrition_model.joblib
├── outputs/                model_comparison.csv, cross_validation.csv, feature_importance.csv, dashboard.png, eda/
└── logs/                   pipeline.log, audit.csv (created by the app)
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

Expected result: all tests pass.

## Access control (optional)

Set these environment variables before starting the dashboard:

```
ANCHOR_HR_PASSCODE=...        full access
ANCHOR_MANAGER_PASSCODE=...   aggregate views only (no individual lists or lookups)
```

If neither is set, the app runs open as HR and shows a warning. This is a simple gate for pilots, not real authentication.

## Data workflow

1. **Loading** (`data_loader.py`): checks that the file exists, is a CSV and has rows. Each failure raises a specific `DataLoadError`.
2. **Validation** (`validation.py`): raises an error for missing columns, text in numeric columns and unexpected target values. It logs warnings for missing values, duplicate rows, and tenure columns that exceed `YearsAtCompany`. The real dataset passes with no warnings.
3. **Cleaning** (`cleaning.py`): keeps the 27 model features, removes duplicates and incomplete rows, and converts Attrition to 1 (left) and 0 (stayed). `EmployeeCount`, `StandardHours` and `Over18` are dropped because they hold one value for every employee, and `EmployeeNumber` is dropped because it is only an ID. The dashboard keeps it only to label results.
4. **Protected attributes:** `Age`, `Gender` and `MaritalStatus` are excluded from the model (`PROTECTED_COLUMNS` in `config.py`). They stay in the raw file so the dashboard's fairness view can compare scores across groups. Setting `USE_PROTECTED_FEATURES = True` puts them back for comparison.
5. **Features** (`features.py`): the 5 text columns are one-hot encoded with the first category dropped to avoid redundant columns, and the 22 numeric columns are standardised. Both steps are inside a scikit-learn pipeline, so they are learned from training data only, which prevents test data leaking into preprocessing. The satisfaction scales (1 to 4) are treated as numbers, which is a simplification.
6. **Split:** 80% training, 20% test, stratified so both sets keep about 16% leavers, with a fixed random seed for reproducibility.

## Models and results

Four models were trained on the same split: logistic regression and random forest, each with and without balanced class weights. Results on the 294 held-out employees, where "Left" is the class of interest:

| Model | Accuracy | Precision (Left) | Recall (Left) | F1 (Left) | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.871 | 0.696 | 0.340 | 0.457 | 0.793 |
| Logistic Regression (Balanced) | 0.765 | 0.366 | 0.638 | 0.465 | 0.782 |
| Random Forest | 0.837 | 0.455 | 0.106 | 0.172 | 0.779 |
| Random Forest (Balanced) | 0.823 | 0.414 | 0.255 | 0.316 | 0.771 |

Five-fold stratified cross-validation (mean ± standard deviation, `outputs/cross_validation.csv`) shows how much the metrics move from split to split:

| Model | ROC AUC | Precision (Left) | Recall (Left) |
| --- | --- | --- | --- |
| Logistic Regression | 0.822 ± 0.026 | 0.724 ± 0.070 | 0.401 ± 0.046 |
| Logistic Regression (Balanced) | 0.818 ± 0.028 | 0.361 ± 0.037 | 0.713 ± 0.029 |
| Random Forest | 0.805 ± 0.029 | 0.830 ± 0.140 | 0.143 ± 0.027 |
| Random Forest (Balanced) | 0.799 ± 0.031 | 0.555 ± 0.063 | 0.342 ± 0.034 |

Confusion matrix for the final model:

| | Predicted Stayed | Predicted Left |
| --- | --- | --- |
| Actual Stayed | 240 | 7 |
| Actual Left | 31 | 16 |

**Reading the results**

- About 84% of employees stayed, so a model that always predicts "Stayed" scores about 84% accuracy. Accuracy alone is therefore misleading, and recall and precision for the Left class matter more.
- The four models have similar ROC AUC (0.77 to 0.79 on the test split). ROC AUC measures how well a model ranks employees by risk without depending on a cut-off. Random Forest's low recall at the default 50% cut-off therefore reflects how it uses that cut-off, not an inability to rank risk.

**Effect of removing protected attributes.** With `Age`, `Gender` and `MaritalStatus` included, the same model scored a test ROC AUC of 0.801 and recall of 0.340, and a cross-validated ROC AUC of 0.828 ± 0.022. Without them it scores 0.793, 0.340 and 0.822 ± 0.026. The difference is smaller than the fold-to-fold variation, so excluding them costs almost nothing.

**Final model: logistic regression (without class weights).** Its ranking quality matches the others, its probabilities are not inflated by class weighting, and its coefficients let the dashboard show the factors behind each score. The precision/recall trade-off is controlled by the dashboard's risk slider instead of by class weights. The balanced version has higher recall and F1 and is a reasonable alternative if catching more leavers matters more than avoiding false alarms.

**Strongest coefficients in the final model** (`outputs/feature_importance.csv`):

| Feature | Coefficient |
| --- | --- |
| OverTime_Yes | +1.674 |
| JobRole_Laboratory Technician | +1.276 |
| BusinessTravel_Travel_Frequently | +1.265 |
| Department_Research & Development | -1.217 |
| EducationField_Other | -1.174 |
| JobRole_Research Director | -0.958 |
| TotalWorkingYears | -0.845 |
| JobRole_Sales Representative | +0.801 |

Overtime and frequent travel increase estimated risk, which agrees with the exploratory analysis. Coefficients for encoded categories are relative to the dropped baseline category (the first alphabetically, for example Human Resources for Department), and correlated features such as department and job role share effects, so individual category coefficients should be read with caution.

**Dashboard risk levels:** Low below 20%, Medium from 20% to 50%, High at 50% or more. These cut-offs were chosen by judgement, not tuned. On the demo file they give 221 Low, 50 Medium and 23 High employees.

## Engineering decisions

- **Modules with one job each,** so each stage can be tested and changed on its own.
- **One configuration file,** so paths, seeds and column lists are defined once.
- **Custom exceptions and validation,** so bad files fail with a clear message instead of a traceback, in both the pipeline and the dashboard.
- **Logging** to the screen and to `logs/pipeline.log`, so a run can be reviewed afterwards.
- **A single saved pipeline** (preprocessing plus classifier), so uploaded files are encoded exactly like the training data.
- **No machine learning code in `app.py`,** keeping the interface separate from the logic. The employee lookup logic lives in `predict.py` and is tested there.
- **Tests** covering loading errors, validation, cleaning, the split (sizes, no overlap, class balance, reproducibility), model saving and loading, scoring, the employee lookup, the cost and playbook helpers, and a check that changing `Age`, `Gender` or `MaritalStatus` never changes a score.
- Classes and advanced Python features were not used where plain functions were enough.

## Limitations

- The data is synthetic and unusually clean, so results do not represent real workforce behaviour. This is a working prototype.
- It is a single snapshot with no time dimension, so it cannot show how factors changed before someone left.
- Only 237 employees left, and 47 are in the test set, so the single-split metrics are noisy (cross-validation is reported to show the spread). A recall of 0.34 means 16 of 47 leavers were found.
- The model has moderate predictive power, so scores suit flagging relative risk, not confident judgements about individuals.
- Top risk drivers describe what the model uses, not what causes someone to leave. Patterns in the data do not prove causation.
- Satisfaction scores are self-reported and subjective.
- Cost figures are planning estimates driven by the replacement-cost assumption in the sidebar, not measured costs.
- Risk cut-offs are not tuned, and the pay-rate columns (`DailyRate`, `HourlyRate`, `MonthlyRate`) were kept without testing whether they help.
- Uploaded files must contain the same columns as the training data. A real company file would need column mapping first.
- The dashboard re-scores the uploaded file each time a control changes, which is fine at this size but would need caching for large files.
- The dashboard screens themselves have no automated tests, only manual checks, including uploading bad files.
- A score about a named person is sensitive. The passcode gate and audit log are suitable for a pilot, not for real employee data without proper authentication and a lawful basis for processing (for example under India's DPDP Act 2023 or the GDPR).
- Removing protected attributes does not remove their influence. On the demo file at a 30% threshold, 32% of employees under 30 are flagged against 9% of those aged 50 and over, and 33% of single employees against 8% of divorced employees, even though neither attribute is a model input. Related columns such as tenure, job level and stock options act as proxies. These patterns exist in the data, but they must be reviewed before the scores are used in any way that affects people. A full fairness audit has not been done.

## Future improvements

- Tune the decision threshold and risk cut-offs using cross-validation and a cost-based criterion.
- Hyperparameter search and probability calibration.
- A full fairness audit (for example error rates by group, and testing whether removing proxy columns reduces the gaps).
- Observed attrition rates shown beside modelled averages in the hotspot charts.
- Column mapping so companies can upload files with different column names.
- A group-level what-if view, for example the effect of reducing overtime in one role, presented as association, not cause.
- Caching the scoring step in the dashboard.
- Real authentication (single sign-on and role management) before any use with real employee data.