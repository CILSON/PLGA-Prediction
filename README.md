# PLGA Nanoparticle Property Prediction

Machine-learning research study for predicting three experimentally measured PLGA nanoparticle properties:

- **Encapsulation Efficiency (EE)**
- **Loading Capacity (LC)**
- **Particle Size**

The notebook combines exploratory data analysis, multicollinearity analysis, baseline regression, model comparison, Optuna-based model and hyperparameter selection, repeated cross-validation, feature importance, SHAP analysis, and residual evaluation.

> **Research project:** The reported results are specific to the dataset and experimental workflow in the notebook. They should not be interpreted as validated real-world predictive performance without independent external validation.

---

## Project Overview

The workflow is structured as:

```text
Experimental Dataset
        ↓
Data Inspection & Cleaning
        ↓
Exploratory Data Analysis
        ↓
Correlation Analysis
        ↓
VIF / Multicollinearity Analysis
        ↓
Train / Test Split
        ↓
Baseline Regression
        ↓
Optuna Model + Hyperparameter Search
        ↓
Best Model for Each Target
        ↓
Repeated Cross-Validation
        ↓
Feature Importance + SHAP
        ↓
Predicted vs Actual
        ↓
Residual Analysis
```

---

## Dataset

The dataset contains:

- **433 rows**
- **18 columns**
- **15 independent features**
- **3 dependent targets**
  - `EE`
  - `LC`
  - `particle_size`

The notebook identifies **3 duplicate rows**, which are removed before modeling.

No null values are present in the original dataset.

### Input Features

The notebook works with experimental and molecular descriptors including:

```text
polymer_MW
LA/GA
mol_MW
mol_logP
mol_TPSA
mol_melting_point
mol_Hacceptors
mol_Hdonors
mol_heteroatoms
drug/polymer
surfactant_concentration
surfactant_HLB
aqueous/organic
pH
solvent_polarity_index
```

### Prediction Targets

```text
EE              Encapsulation Efficiency
LC              Loading Capacity
particle_size   Particle Size
```

---

## Exploratory Data Analysis

The notebook performs several EDA steps before model development:

- Distribution plots
- Histograms with KDE
- Standardized feature boxplots
- Feature-level boxplots
- Correlation matrix
- High-correlation pair identification
- Variance Inflation Factor (VIF) analysis

### Important observations

Strong correlations are present among several molecular descriptors. For example:

```text
mol_TPSA ↔ mol_heteroatoms      ≈ 0.936
mol_Hacceptors ↔ mol_heteroatoms ≈ 0.919
mol_TPSA ↔ mol_Hacceptors       ≈ 0.884
mol_MW ↔ mol_heteroatoms        ≈ 0.812
```

The VIF analysis also indicates substantial multicollinearity, particularly for:

```text
mol_heteroatoms
mol_MW
mol_TPSA
solvent_polarity_index
mol_Hacceptors
mol_logP
```

Because the dataset is experimental, the notebook retains outliers rather than removing them arbitrarily.

For linear models, **Yeo-Johnson transformation** and **L1 regularization** are used to help handle skewed features and correlated predictors.

---

# Modeling Strategy

Each target is treated as a separate regression problem.

## Baseline Models

The notebook first evaluates linear approaches using:

- Linear Regression
- Lasso
- LassoCV

The linear models use a pipeline containing:

```text
Yeo-Johnson Power Transformation
        ↓
Regression Model
```

Repeated K-fold cross-validation is used to assess generalization.

---

## Nonlinear Models

The model-selection stage considers several nonlinear model families:

- Support Vector Regression (SVM/SVR)
- Random Forest
- CatBoost
- Gradient Boosting
- XGBoost

---

# Optuna Optimization

Optuna is used to search across both:

1. **Model family**
2. **Model hyperparameters**

The search space includes:

```text
SVM
Random Forest
CatBoost
Gradient Boosting
XGBoost
```

Each target uses:

```python
study.optimize(objective, n_trials=50)
```

The optimization objective is to maximize **R²**.

This allows the notebook to compare different model families within the same automated optimization framework instead of manually selecting a single algorithm beforehand.

---

# Target 1 — Encapsulation Efficiency (EE)

For `EE`, the workflow compares linear and nonlinear regression models before performing Optuna optimization.

### Baseline

The linear baseline achieved:

| Metric | Result |
|---|---:|
| Test R² | 0.315 |
| Repeated CV R² | 0.236 ± 0.102 |
| MAE | 15.557 |
| RMSE | 20.818 |

The Lasso model produced a very similar result:

| Metric | Result |
|---|---:|
| Test R² | 0.315 |
| Repeated CV R² | 0.238 ± 0.101 |
| MAE | 15.556 |
| RMSE | 20.804 |

This indicates that the relationship between the available descriptors and EE is not well captured by a simple linear model.

### Optuna

The 50-trial Optuna search selected **XGBoost**.

Best optimization score:

```text
R² = 0.614
```

Selected configuration:

```text
n_estimators      = 344
learning_rate     = 0.03757
max_depth         = 5
subsample         = 0.69583
colsample_bytree  = 0.81557
reg_alpha         = 0.15311
reg_lambda        = 15.05211
```

Final XGBoost evaluation:

| Metric | Result |
|---|---:|
| Repeated CV R² | **0.636 ± 0.089** |
| Train R² | 0.896 |
| Test R² | **0.641** |

---

# Target 2 — Loading Capacity (LC)

### Baseline

The linear baseline achieved:

| Metric | Result |
|---|---:|
| Test R² | 0.681 |
| Repeated CV R² | 0.736 ± 0.049 |
| MAE | 2.516 |
| RMSE | 3.665 |

Lasso produced:

| Metric | Result |
|---|---:|
| Test R² | 0.682 |
| Repeated CV R² | 0.737 ± 0.048 |
| MAE | 2.504 |
| RMSE | 3.662 |

### Optuna

The 50-trial search selected **XGBoost**.

Best Optuna score:

```text
R² = 0.807
```

Selected configuration:

```text
n_estimators      = 538
learning_rate     = 0.01253
max_depth         = 4
subsample         = 0.60094
colsample_bytree  = 0.86605
reg_alpha         = 0.10217
reg_lambda        = 1.02983
```

Final XGBoost evaluation:

| Metric | Result |
|---|---:|
| Repeated CV R² | **0.824 ± 0.107** |
| Train R² | 0.970 |
| Test R² | **0.881** |

LC is the strongest-performing target in the recorded notebook experiments.

---

# Target 3 — Particle Size

### Baseline

The linear baseline achieved:

| Metric | Result |
|---|---:|
| Test R² | 0.473 |
| Repeated CV R² | 0.352 ± 0.088 |
| MAE | 54.038 |
| RMSE | 77.836 |

Lasso produced:

| Metric | Result |
|---|---:|
| Test R² | 0.479 |
| Repeated CV R² | 0.358 ± 0.076 |
| MAE | 53.554 |
| RMSE | 77.394 |

### Optuna

The 50-trial search selected **CatBoost**.

Best Optuna score:

```text
R² = 0.722
```

Selected configuration:

```text
iterations          = 526
learning_rate       = 0.04637
depth               = 6
l2_leaf_reg         = 10.45157
random_strength     = 1.14839
bagging_temperature = 1.89427
```

Final CatBoost evaluation:

| Metric | Result |
|---|---:|
| Repeated CV R² | **0.771 ± 0.084** |
| Train R² | 0.942 |
| Test R² | **0.721** |

---

# Results Summary

| Target | Best Model | CV R² | Test R² |
|---|---|---:|---:|
| **EE** | XGBoost | 0.636 ± 0.089 | **0.641** |
| **LC** | XGBoost | 0.824 ± 0.107 | **0.881** |
| **Particle Size** | CatBoost | 0.771 ± 0.084 | **0.721** |

The results show that the best-performing algorithm is **target-dependent**:

```text
EE              → XGBoost
LC              → XGBoost
Particle Size   → CatBoost
```

This is one reason the notebook evaluates multiple model families rather than assuming one algorithm will work best for all three properties.

---

# Model Interpretability

The notebook includes two forms of model interpretation.

## Feature Importance

For the final tree-based models, feature importance is extracted directly from the trained estimator.

## SHAP

SHAP is used to investigate how input features contribute to predictions:

```python
explainer = shap.Explainer(model)
shap_values = explainer(X_train)

shap.summary_plot(shap_values, X_train)
```

This provides a more detailed view of feature contribution than raw model feature importance alone.

---

# Prediction & Error Analysis

For the final models, the notebook generates:

### Predicted vs Actual

Comparison of:

```text
Experimental values
        vs
Predicted values
```

with the ideal prediction line.

### Residual Analysis

Residual plots are used to inspect:

```text
Predicted value
        vs
Prediction error
```

This provides an additional diagnostic beyond R², MAE, and RMSE.

---

# Reproducibility

The main train/test split uses:

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=101
)
```

Repeated cross-validation uses:

```python
RepeatedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=101
)
```

Optuna searches use **50 trials per target**.

Exact results may vary depending on:

- Dataset version
- Package versions
- Optuna trial sequence
- Computational environment
- Randomized estimator behavior

---

# Requirements

The notebook uses the following main Python libraries:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
catboost
optuna
shap
statsmodels
openpyxl
```

Install them with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost catboost optuna shap statsmodels openpyxl
```

---

# Running the Notebook

The project is implemented as a Jupyter/Colab notebook.

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

or install the packages listed above.

### 2. Provide the dataset

The notebook loads the processed dataset from:

```text
mp_dataset_processed.xlsx
```

Update the file path in the notebook if your dataset is stored elsewhere.

### 3. Run the notebook

```bash
jupyter notebook
```

Then open:

```text
PLGA.ipynb
```

Run the cells sequentially to reproduce the analysis.

---

# Project Structure

A clean repository layout would be:

```text
PLGA-Prediction/
│
├── PLGA.ipynb
├── README.md
├── requirements.txt
│
├── data/
│   └── mp_dataset_processed.xlsx
│
└── results/
    ├── predicted_vs_actual_EE.png
    ├── predicted_vs_actual_LC.png
    └── predicted_vs_actual_Particle_Size.png
```

If the experimental dataset cannot be publicly redistributed, keep it out of the repository and document how the notebook expects the file to be supplied.

---

# Limitations & Future Work

The current notebook is a research experiment rather than a production prediction system.

Potential improvements include:

- Nested cross-validation for model selection
- Independent external validation
- More systematic feature engineering
- Dataset expansion
- Uncertainty / prediction intervals
- SHAP dependence plots
- Optuna study persistence and experiment tracking
- More rigorous leakage checks
- Repeated independent train/test splits
- Model calibration and stability analysis
- Comparison with additional ensemble methods

A particularly useful next step would be testing whether the selected models retain their performance on an **independent experimental dataset**.

---

# Disclaimer

This repository contains an experimental machine-learning analysis.

The reported R², MAE, RMSE, and cross-validation results describe performance under the specific dataset split and methodology used in the notebook. They do not establish that the models will generalize to unseen experimental conditions or external datasets.

---

## Author

**Siddharth Cilson**

IIT (BHU), Varanasi

Focus areas:

- Machine Learning
- Quantitative Finance
- AI Systems
- Automation
