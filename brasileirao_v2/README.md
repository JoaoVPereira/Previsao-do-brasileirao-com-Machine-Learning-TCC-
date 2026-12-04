# Brasileirão Match Outcome Prediction

**English**  
Machine Learning project that predicts the outcome of Brazilian Série A football matches (Home Win, Draw or Away Win) using historical data from 2006 to 2021.

**Português**  
Projeto de Machine Learning que prevê o resultado de partidas do Brasileirão Série A (Vitória do Mandante, Empate ou Vitória do Visitante) a partir de dados históricos de 2006 a 2021.

---

## Overview

The model uses match-level features such as Elo ratings, attack and defense strength, season form, streaks, goals and head-to-head history to estimate the probability of each possible result.

Evaluation uses a temporal split:
- **Training**: seasons 2006–2020  
- **Test**: full 2021 season (492 matches)

SMOTE is applied only on the training set. Feature scaling is fitted only on training data.  
Hyperparameters for Random Forest, SVM and Neural Network are selected with RandomizedSearchCV (stratified CV).

---

## Changes from the previous version

| Previous version | Current version |
|------------------|-----------------|
| StandardScaler fitted on the full dataset | Scaler fitted only on the training set |
| SMOTE applied without clear train/test separation | SMOTE applied only on the training set |
| Inconsistent feature count between train and test (30 vs 29) | Same feature set used throughout |
| Random train/test split | Temporal split (train ≤ 2020, test = 2021) |
| Final test on the last 50 matches of 2021 only | Final test on the full 2021 season (492 matches) |
| Evaluation focused mainly on accuracy | Accuracy, Macro F1, classification report and confusion matrices |
| GridSearch used in a limited / informal way | RandomizedSearchCV with stratified CV and pipeline (scaler + SMOTE + model) for RF, SVM and Neural Network |
| Extreme / poorly justified hyperparameters | Hyperparameters selected by cross-validation |
| Unstructured notebooks and repeated code | Organized notebooks with a clear pipeline |
| Column names in Portuguese / mixed style | Standardized English snake_case column names |
| Models saved with inconsistent names | Models and scaler saved with joblib in a dedicated folder |

---

## Dataset

| Item | Value |
|------|-------|
| Matches | 6,080 |
| Seasons | 2006 – 2021 |
| Target | `result` (0 = Draw, 1 = Home Win, 2 = Away Win) |

### Main features

- Elo rating (home & away)
- Attack and defense strength
- Season win / draw / loss percentages
- Win and loss streaks
- Goals scored and conceded
- Days between matches
- Head-to-head record

Class distribution (full dataset):

| Result | Count | Percentage |
|--------|------:|----------:|
| Home Win | 3,013 | 49.5% |
| Draw | 1,633 | 26.9% |
| Away Win | 1,434 | 23.6% |

---

## Models

Algorithms trained:

- Naive Bayes  
- K-Nearest Neighbors  
- Random Forest  
- Support Vector Machine (SVM)  
- Neural Network (MLP)

Hyperparameter search (RandomizedSearchCV + stratified 3-fold CV) was applied to Random Forest, SVM and Neural Network.

### Results on 2021 season (tuned models)

| Model | CV F1 Macro | Test Accuracy | Test F1 Macro |
|-------|-------------|---------------|---------------|
| SVM | 0.381 | **44.5%** | **0.405** |
| Random Forest | 0.379 | 41.5% | 0.349 |
| Neural Network | 0.360 | 37.0% | 0.338 |

Best parameters found:

- **SVM**: `C=10`, `gamma=0.001`
- **Random Forest**: `n_estimators=100`, `max_depth=16`, `min_samples_split=2`, `min_samples_leaf=1`
- **Neural Network**: `hidden_layer_sizes=(100,)`, `alpha=0.001`, `learning_rate_init=0.001`

---

## Project Structure

```text
brasileirao_v2/
├── README.md
├── requirements.txt
├── data/
│   └── processed/
│       ├── brasileirao_processed.csv
│       └── dataset_info.json
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling.ipynb
│   ├── 04_evaluation_and_comparison.ipynb
│   └── 05_visualizations.ipynb
├── models/
│   ├── *_tuned.joblib
│   └── ...
└── reports/
    ├── figures/
    └── metrics/
```

---

## How to Run

```bash
python -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows

pip install -r requirements.txt
jupyter notebook notebooks/
```

Run the notebooks in order (01 → 05).  
Notebook 03 includes the hyperparameter search (it may take a few minutes).

---

## Tech Stack

- Python 3.10+
- pandas, numpy
- scikit-learn
- imbalanced-learn
- matplotlib, seaborn
- joblib

---

## License

Educational and portfolio use.
