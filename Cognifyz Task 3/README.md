Cuisine Classification with Random Forest

Description

- Overview: This repository contains a Python script, `code.py`, that trains a Random Forest classifier to predict the primary cuisine (top cuisines only) for restaurants using features such as city, price range, average cost for two, delivery/table-booking flags, aggregate rating and votes.

- Purpose: Educational/demo pipeline showing data preprocessing, feature encoding, training, evaluation and plotting a confusion matrix.

Files

- `code.py` — Main script that loads `Dataset .csv`, preprocesses data, trains a model, evaluates it, and shows a confusion matrix.

- `Dataset .csv` — Input dataset (CSV) expected in the project root. Note the filename contains a space: `Dataset .csv`.

- `requirements.txt` — Minimal Python dependencies required to run the script.

Requirements

- Python: 3.8+ recommended
- Python packages: See `requirements.txt`. At minimum: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`.

Quick Setup (PowerShell)

```
python -m venv .venv
; .\.venv\Scripts\Activate.ps1
; pip install -r requirements.txt
```

Run (PowerShell)

```
; python code.py
```

Expected Output

- Console prints: overall accuracy and a classification report.
- A confusion matrix plot visualizing true vs predicted cuisine classes.

Contributing

- Improvements welcome: better preprocessing, hyperparameter tuning, cross-validation, or saving model artifacts.
