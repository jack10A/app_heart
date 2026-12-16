<div align="center">

# Heart Disease Prediction Dashboard

A Streamlit dashboard and a full scikit-learn pipeline on 70,000 patient records.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white&style=flat-square)
![Streamlit 1.40+](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white&style=flat-square)
![scikit-learn 1.4+](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white&style=flat-square)
![pandas 2.0+](https://img.shields.io/badge/pandas-2.0%2B-150458?logo=pandas&logoColor=white&style=flat-square)

</div>

![The dashboard scoring a patient profile](dashboard.png)

## What it does

- Cleans the raw data and reports exactly what changed.
- Reduces the features two ways: PCA, and feature selection.
- Compares four classifiers on both feature sets.
- Clusters patients with K-Means and hierarchical clustering.
- Scores a patient profile in the dashboard, next to the model's own evaluation.

## Dataset

Kaggle Cardiovascular Disease dataset (Svetlana Ulianova): 70,000 patient records, 11 features and a binary `cardio` target, semicolon separated, age stored in days. `course/cardio_train.csv` is the copy used here.

`clean_cardio_data` in `data_utils.py` drops `id`, drops duplicate rows, converts age to years and keeps only plausible values (age 25-100, height 120-220 cm, weight 35-200 kg, systolic 80-250, diastolic 40-160, systolic above diastolic): 70,000 rows in, 68,572 out.

## Results

From `course/model_comparison_results.csv`, 20% test split, random_state 42:

| Dataset | Model | Test accuracy | AUC |
|---|---|---:|---:|
| Feature-selected | Logistic Regression | 0.7220 | 0.7862 |
| Feature-selected | Linear SVM | 0.7211 | 0.7861 |
| PCA | Logistic Regression | 0.7205 | 0.7817 |
| PCA | Linear SVM | 0.7188 | 0.7815 |
| PCA | Random Forest | 0.7060 | 0.7640 |
| Feature-selected | Random Forest | 0.6828 | 0.7354 |
| Feature-selected | Decision Tree | 0.6399 | 0.6436 |
| PCA | Decision Tree | 0.6269 | 0.6274 |

The tree models overfit: training accuracy lands between 0.93 and 0.995 against the test scores above, and the Fit Type column in the CSV marks them. Logistic regression on the five selected features has the best test AUC, and that is the model Step 7 saves.

## Pipeline

Run from `course/`, in this order:

```bash
python 01_data_preprocessing.py      # clean, save cardio_cleaned.csv, EDA plots
python 02_pca_analysis.py            # standardise, PCA, keep 9 components, save cardio_pca.csv
python 03_feature_selection.py       # Random Forest importance, RFE, chi-square
python 04_supervised_learning.py     # 4 models x 2 feature sets, save model_comparison_results.csv
python 05_unsupervised_learning.py   # K-Means and hierarchical clustering against the target
python "Step 6 – Hyperparameter Tuning.py"    # GridSearchCV and RandomizedSearchCV, minutes not seconds
python "Step 7 – Save the Best Model.py"      # fit the final model, save best_model.pkl and scaler.pkl
```

## Dashboard

```bash
cd course
streamlit run app.py     # then open http://localhost:8501
```

The sidebar takes age, systolic and diastolic pressure, cholesterol level and weight. The dashboard shows the prediction and its probability, a correlation heatmap, per-feature distributions with the patient value marked, dataset insights, and a confusion matrix for the saved model computed on the spot.

`.devcontainer/` runs Python 3.11 and starts the same app on port 8501 in a Codespace.

## Notebooks

`course/discussion_notebooks/` walks through the same steps with the reasoning behind each choice: 13, 10, 6, 9 and 5 discussion steps for stages 01 to 05.

## Files

- `app.py`, `data_utils.py`, `visualizations.py`, `train_model.py` supporting code
- `requirements.txt` dependencies
- `best_model.pkl`, `scaler.pkl` the model and scaler the dashboard loads
- `cardio_train.csv`, `cardio_cleaned.csv`, `cardio_pca.csv` data at each stage
- `model_comparison_results.csv`, `roc_curve_*.png`, `confusion_matrix_*.png`, `fit_comparison_*.png` results

Coursework, not a medical device.
