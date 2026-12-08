# Customer Churn Prediction

This project explores a synthetic telecom dataset and trains a Logistic Regression baseline to predict customer churn. The Python modules are shared by the command-line workflow and the exploration notebook.

## Set up the environment

Run these commands from the project root with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `py -3.12 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`.

## Generate, train, and evaluate

```bash
python -m src.data
python -m src.train
python -m src.evaluate
python -m unittest discover -s tests -v
```

- `src/data.py` writes the seeded dataset to `data/raw/churn.csv` and defines the stratified 80/20 split. The workflow also generates the same data in memory when the CSV is absent.
- `src/features.py` defines median imputation and scaling for numeric features, plus most-frequent imputation and one-hot encoding for categorical features.
- `src/train.py` fits preprocessing and the classifier on the training set, then writes them together to `models/churn_pipeline.joblib`.
- `src/evaluate.py` loads the pipeline and prints accuracy, precision, recall, F1-score, and ROC-AUC on the held-out test set.

The generator and split use seed `42`. Churn is the positive class (`1`). The classifier uses its default decision rule, and ROC-AUC uses the churn probabilities. The included artifact was trained with the versions in `requirements.txt`.

## Exploration notebook and report

Start JupyterLab from the activated environment.

```bash
jupyter lab notebooks/session1_student_lab.ipynb
```

Run all cells to reproduce the exploration, churn distribution, confusion matrix, and ROC curve. The one-page [lab report](output/pdf/lab_session1_report.pdf) contains the test metrics and answers to the lab questions.
