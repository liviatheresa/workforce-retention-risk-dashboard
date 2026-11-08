# Research Notes: ANCHOR

Concepts I had to understand beyond the earlier coursework while building this project.

## 1. Why accuracy is misleading with imbalanced classes

- **What I needed to understand:** 84% of employees stayed, so my first models looked good on accuracy.
- **What I researched:** precision, recall, F1 and the confusion matrix.
- **What I learned:** a model that always predicts "Stayed" scores about 84% without finding anyone who leaves, so I judge models on recall and precision for the Left class.
- **How I applied it:** `evaluate.py` reports these per model, and the final model's confusion matrix shows 16 of 47 leavers found.
- **Why:** recall matters most because a missed leaver is costlier than an unnecessary conversation.

## 2. ROC AUC versus a fixed cut-off

- **What I needed to understand:** why Random Forest had very low recall but a ROC AUC similar to logistic regression.
- **What I researched:** what ROC AUC measures and how the 0.5 cut-off affects precision and recall.
- **What I learned:** ROC AUC measures how well a model ranks employees regardless of cut-off. The models rank risk about equally well (0.78 to 0.80). Recall changes with the threshold.
- **How I applied it:** I corrected my earlier notebook claim that class weights barely helped Random Forest, because the rebuilt pipeline gave different numbers. I also added a risk threshold slider to the dashboard.
- **Why:** it justifies choosing logistic regression and controlling the trade-off with a threshold.

## 3. Scikit-learn pipelines and data leakage

- **What I needed to understand:** how to apply the same preprocessing to training data, test data and uploaded files.
- **What I researched:** `Pipeline`, `ColumnTransformer`, and why scalers must be fitted on training data only.
- **What I learned:** putting preprocessing inside the pipeline means it is learned during `fit` on training data only, and the same object can be saved and reused.
- **How I applied it:** `features.py` builds the preprocessor and `models.py` bundles it with each classifier.
- **Why:** this prevents leakage and lets the dashboard score a raw CSV from one saved file.

## 4. Stratified splitting and reproducibility

- **What I needed to understand:** how to keep the share of leavers the same in training and test data.
- **What I researched:** `train_test_split` with `stratify` and `random_state`.
- **What I learned:** stratifying keeps the proportion of leavers equal in both sets, and a fixed seed makes the split repeatable.
- **How I applied it:** a stratified 80/20 split with seed 42, checked by tests for sizes, no overlap and reproducibility.
- **Why:** with only 237 leavers, an unlucky random split could badly distort the test results.

## 5. One-hot encoding and the dummy variable trap

- **What I needed to understand:** how to turn text categories into numbers without implying an order.
- **What I researched:** one-hot encoding, `drop="first"`, and `handle_unknown="ignore"`.
- **What I learned:** dropping one category per column avoids redundant columns, and the remaining coefficients are relative to the dropped category. Ignoring unknown categories stops the dashboard failing on a value it has not seen.
- **How I applied it:** `build_preprocessor` in `features.py`.
- **Why it matters for results:** coefficients such as Department_Research & Development are relative to a baseline category, so they must be interpreted carefully.

## 6. Explaining a logistic regression prediction

- **What I needed to understand:** how to show which factors raise one employee's risk.
- **What I researched:** how logistic regression combines features into a score.
- **What I learned:** each feature's contribution is its coefficient times the employee's scaled value, so the largest positive contributions are the top drivers.
- **How I applied it:** `compute_contributions` and `top_risk_drivers` in `predict.py`, which feed the ranked list and the employee lookup.
- **Why:** it explains the model's estimate, not why someone leaves. These are associations, not causes.

## 7. Showing one person's score in context

- **What I needed to understand:** a single probability such as 62% means little on its own, and a score about a named person is sensitive.
- **What I researched:** percentile ranks, and responsible-use practice for individual-level predictions.
- **What I learned:** comparing a person with the rest of the workforce (the share of employees with a lower estimate, plus the company average) gives the number context. Individual scores also need clear limits on how they can be used.
- **How I applied it:** `get_employee_record` in `predict.py` returns the percentile and company average, and the lookup tab shows a caption that the score is an estimate to start a supportive conversation, never a basis for decisions about the person. The lookup rejects unknown or non-numeric input with a clear message.
- **Why:** it keeps the logic testable outside the interface, and it matches the project's responsible-use framing. The tool has no access control, so it is a prototype and not suitable for real employee data as it stands.

## 8. Defensive programming and testing

- **What I needed to understand:** how to make the program fail clearly and prove it works.
- **What I researched:** custom exceptions, `pytest.raises`, fixtures and `tmp_path`.
- **What I learned:** failures should have specific names and clear messages, and tests should cover bad input as well as good input.
- **How I applied it:** `exceptions.py`, validation in the loader and the dashboard, and 35 tests using a small fake dataset in `conftest.py`.
- **Why:** an uploaded file from a real company will not always be clean.

## 9. IQR outlier checks (from the earlier exploratory analysis)

- **What I researched:** the interquartile range method for finding outliers.
- **What I learned:** the IQR rule flags many valid values in discrete columns such as `TrainingTimesLastYear`, so I documented this as a limitation and did not remove rows.
- **How I applied it:** in `eda_notebook.ipynb`.