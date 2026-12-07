# Lab

## Customer Churn Prediction: From Notebook to Structured ML Project

## Business context

A telecommunications provider wants to identify customers who may leave its service.
You are asked to build a first classification baseline and organize the work as a maintainable
Python project. 

## Lab 1 – Explore data and train a baseline (cf. Notebook)

### Tasks

1. Generate or load the dataset.
2. Inspect dimensions, data types, descriptive statistics and missing values.
3. Plot the target distribution and discuss class imbalance.
4. Separate features (`X`) from target (`y`).
5. Create a train/test split using `test_size=0.20`, `random_state=42` and stratification.
6. Identify numeric and categorical features.
7. Build a preprocessing pipeline:
   - numeric: median imputation and standard scaling;
   - categorical: most-frequent imputation and one-hot encoding.
8. Train a Logistic Regression classifier.
9. Evaluate using accuracy, precision, recall, F1-score and ROC-AUC.
10. Explain why accuracy alone may be misleading for churn prediction.

### Questions

- Which features are numeric and which are categorical?
- Why should the train/test split happen before fitting preprocessing transformations?
- What is the purpose of `handle_unknown="ignore"`?
- In a churn campaign, what are the consequences of low recall? What about low precision?

## Lab 2 – Structure the project and use Git

Create the following structure:

```text
customer-churn-mlops/
├── data/raw/
├── notebooks/
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── train.py
│   └── evaluate.py
├── models/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

### Tasks

1. Create and activate a virtual environment.
2. Move dataset generation/loading into `src/data.py`.
3. Move preprocessing into `src/features.py`.
4. Move training into `src/train.py`.
5. Move evaluation into `src/evaluate.py`.
6. Save the complete fitted Scikit-learn pipeline with joblib.
7. Create a `requirements.txt`.
8. Initialize Git and make at least two meaningful commits.
9. Write a README with setup and execution instructions.

## Submission

Submit:

- The Git repository (or a ZIP of the project).
- The exploration notebook.
- The trained pipeline artifact (optional if too large).
- A short report (one page maximum) containing metrics and answers to the questions.
