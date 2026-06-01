# Hospital Readmission Prediction

Binary classification to predict whether a diabetic patient will be **readmitted within 30 days** of discharge, using the UCI Diabetes 130-US Hospitals dataset. The core of the project is a logistic regression implementation built from scratch in NumPy, compared against a scikit-learn baseline.

---

## Project Structure

```
ML01/
├── Readmission_Prediction.ipynb   # Main notebook
├── dt_utils.py                    # Custom LR class + ICD-9 mapping helper
├── DataSet/
│   └── diabetic_data.csv          # UCI dataset (not tracked by git)
└── README.md
```

---

## Dataset

**Diabetes 130-US Hospitals (1999–2008)** — UCI Machine Learning Repository.

- ~101,000 inpatient encounters across 130 US hospitals
- 50 features: patient demographics, admission details, ICD-9 diagnoses, and 23 diabetes medications
- Target: readmitted within 30 days (`<30` → 1, everything else → 0)
- Class imbalance: ~11% positive class

---

## Pipeline

### Data Cleaning
- Replaced `?` sentinel values with `NaN`
- Dropped columns with >40% missing: `weight` (97%), `max_glu_serum` (95%), `A1Cresult` (83%), `medical_specialty` (49%), `payer_code` (40%)
- Dropped rows where `diag_1` was null (21 rows — no primary diagnosis)
- Filled `diag_2`/`diag_3` nulls with `"none"` (valid — patient had fewer diagnoses)
- Filled `race` nulls with `"Unknown"`

### Feature Engineering
- ICD-9 codes grouped into 9 disease categories (Circulatory, Respiratory, Digestive, Diabetes, Injury, Musculoskeletal, Genitourinary, Neoplasms, Other)
- `age` encoded as ordinal 1–10
- Medication columns encoded as 0/1/2/3 (No / Steady / Up / Down)
- Remaining categoricals one-hot encoded via `pd.get_dummies` (drop_first=True)
- Numerical features standardised with `StandardScaler` (fit on train only)

### Train / Test Split
- 80/20 stratified split on target
- Final feature matrix: 113 columns

---

## Custom Logistic Regression (`dt_utils.py`)

Built entirely in NumPy — no sklearn in the training loop.

```python
model = logistic_regression(lr=1e-3, steps=1000)
model.fit(X_train, y_train, balanced=True)
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)
```

**Key implementation details:**
- Sigmoid activation: `1 / (1 + exp(-z))`
- Binary cross-entropy loss
- Batch gradient descent
- `balanced=True` applies class weights during gradient updates to handle the 9:1 class imbalance:
  - `pos_weight = n / (2 * n_positive)`
  - `neg_weight = n / (2 * n_negative)`

---

## Results

| Model | ROC-AUC | Recall (readmitted) | Precision (readmitted) | F1 (readmitted) |
|---|---|---|---|---|
| NumPy LR (balanced) | 0.639 | 0.54 | 0.17 | 0.25 |
| Sklearn LR (balanced) | 0.675 | 0.55 | 0.18 | 0.27 |

The NumPy implementation reaches within 0.036 ROC-AUC of scikit-learn's optimised solver, validating the correctness of the gradient descent and weighted loss implementation.

> **Note:** Accuracy is not the primary metric here due to class imbalance. A naive classifier predicting all-negative achieves 89% accuracy. ROC-AUC and recall on the positive class are the meaningful measures.

---

## Limitations

- **No regularisation:** the NumPy implementation uses plain gradient descent without L2 regularisation, which accounts for most of the gap vs sklearn (which applies L2 by default).


---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## How to Run

1. Download the dataset and place `diabetic_data.csv` in `DataSet/`
2. Run all cells in `Readmission_Prediction.ipynb`

