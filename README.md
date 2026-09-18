# Adult Income Classifier

A reproducible machine-learning study that compares four classifiers for predicting whether an adult's annual income is **greater than $50K or at most $50K**. The repository combines exploratory data analysis, preprocessing, stratified evaluation, model comparison, and a small FastAPI starter endpoint.

## Value proposition

This project demonstrates an end-to-end tabular classification workflow rather than a single model fit. It loads the repository's Adult dataset files, handles missing values, examines class and feature distributions, encodes categorical variables, scales continuous features inside scikit-learn pipelines, compares four baseline classifiers, and reports both cross-validation and held-out test metrics.

## Overview

The main artifact is [`Adult_Income_Dataset_Classifier.ipynb`](Adult_Income_Dataset_Classifier.ipynb), prepared for a machine-learning assignment. It uses the Adult Income Dataset files stored in this repository: [`adult.data`](adult.data), [`adult.test`](adult.test), and the accompanying schema/source notes in [`adult.names`](adult.names) and [`old.adult.names`](old.adult.names).

The notebook concatenates the training and test files into one analysis dataframe, removes rows containing missing values, and drops `education` and `fnlwgt` before modeling. It label-encodes `sex` and the income target, one-hot encodes the remaining nominal categorical columns, and scales selected continuous features. The notebook also includes descriptive analysis, a correlation heatmap, distribution plots, a two-component PCA visualization, feature-importance analysis for the random forest, ROC curves, and a final comparison table.

The repository also contains [`Main.py`](Main.py), which currently exposes a minimal FastAPI application with a `GET /` route returning `{"Message": "Hello, FastAPI"}`. The API is not wired to the trained notebook models.

## Features

- Loads and combines the local Adult dataset files, including normalization of the trailing period in labels from `adult.test`.
- Audits missing values and removes incomplete rows before modeling.
- Explores numerical distributions, categorical counts, class balance, feature relationships, correlations, and a PCA projection.
- Encodes binary and nominal categorical variables and scales continuous inputs with a `ColumnTransformer`.
- Compares Logistic Regression, Random Forest, K-Nearest Neighbors (KNN), and Gaussian Naive Bayes.
- Uses a stratified 80/20 train/test split (`random_state=42`) and 10-fold shuffled stratified cross-validation (`random_state=42`).
- Reports weighted F1, accuracy, classification reports, ROC/AUC curves, training time, and Random Forest feature importances.
- Includes a FastAPI starter route for future model serving.

## Tech stack

- **Python** with Jupyter Notebook
- **pandas** and **NumPy** for data loading and tabular preparation
- **scikit-learn** for preprocessing, PCA, pipelines, classifiers, cross-validation, and metrics
- **Matplotlib** and **Seaborn** for visual analysis
- **FastAPI** for the minimal API example in `Main.py`

No dependency manifest is currently committed. The installation command below is therefore derived from the imports present in the notebook and `Main.py`.

## Repository structure

```text
.
├── Adult_Income_Dataset_Classifier.ipynb  # analysis, preprocessing, modeling, evaluation
├── Main.py                                # minimal FastAPI starter application
├── adult.data                              # Adult dataset training records
├── adult.test                              # Adult dataset test records
├── adult.names                             # dataset attribute and source notes
├── old.adult.names                         # extended dataset documentation
├── Cell 13.png                             # checked-in notebook image artifact
└── Index                                   # repository file
```

## Workflow

```mermaid
flowchart LR
    A[adult.data + adult.test] --> B[Load with named columns]
    B --> C[Combine records and remove missing rows]
    C --> D[EDA and PCA diagnostics]
    C --> E[Drop education and fnlwgt]
    E --> F[Encode categorical features]
    F --> G[Train/test split and 10-fold stratified CV]
    G --> H[Preprocessing pipeline]
    H --> I[Logistic Regression]
    H --> J[Random Forest]
    H --> K[KNN]
    H --> L[Gaussian Naive Bayes]
    I --> M[Metrics and model comparison]
    J --> M
    K --> M
    L --> M
```

## Setup

The repository does not include `requirements.txt`, `pyproject.toml`, or another package manifest. Create an environment and install the packages used by the checked-in code:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install jupyter pandas numpy scikit-learn matplotlib seaborn fastapi uvicorn
```

## Usage

### Run the notebook

Start Jupyter from the repository root so the relative dataset paths resolve:

```bash
jupyter notebook
```

Open `Adult_Income_Dataset_Classifier.ipynb` and run the cells in order. The notebook reads `adult.data` and `adult.test` from the current working directory, so launching it from another directory requires adjusting the working directory or the file paths.

### Run the FastAPI starter

`Main.py` is independent of the notebook and currently serves only a health-style greeting:

```bash
uvicorn Main:app --reload
```

Then open <http://127.0.0.1:8000/>. The interactive API documentation is available at `/docs` while the server is running.

## Results and current status

The notebook's stored outputs report the following comparison. Scores are **weighted F1** unless otherwise noted; training times are the recorded notebook timings and may vary by machine.

| Model | 10-fold mean F1 | CV F1 std. dev. | Held-out F1 | Held-out accuracy | Recorded training time |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8200 | 0.0045 | 0.8187 | 0.8082 | 0.6693 s |
| Random Forest | **0.8422** | **0.0031** | **0.8444** | **0.8458** | 12.8300 s |
| KNN | 0.8331 | 0.0053 | 0.8353 | 0.8386 | 2.7109 s |
| Gaussian Naive Bayes | 0.6257 | 0.0241 | 0.5905 | 0.5701 | 0.1757 s |

Within this experiment, Random Forest is the strongest of the four tested models on both mean cross-validated weighted F1 and held-out accuracy. Its stored classification report shows class-specific F1 scores of 0.90 for the `<=50K` class and 0.67 for the `>50K` class, with overall accuracy of 0.85 on 9,769 held-out records. These results should be treated as notebook experiment outputs, not as a production benchmark: the repository does not contain a trained-model artifact, automated tests, a dependency lockfile, or a deployed prediction API.

## Future improvements

The clearest next step is to turn the notebook experiment into a reproducible application. Add a pinned dependency manifest and a script or pipeline that performs training without relying on manual cell execution. Persist the selected preprocessing and model pipeline, expose a validated prediction endpoint through FastAPI, and add tests for data loading, preprocessing, and inference. Further modeling work could tune hyperparameters, compare class-specific metrics and threshold behavior, investigate the class imbalance, and document fairness and data-governance considerations before any real-world use.

## Dataset notes

The checked-in `adult.names` and `old.adult.names` files identify the data as the Adult dataset derived from 1994 U.S. Census data. They document 48,842 instances, 14 input attributes, the income target, and missing-value information. The notebook uses the local copies and removes rows with missing values before training.

## References

[1]: adult.names "Adult dataset attribute and source notes"
[2]: old.adult.names "Extended Adult dataset documentation"
[3]: Adult_Income_Dataset_Classifier.ipynb "Repository analysis and modeling notebook"
[4]: Main.py "Repository FastAPI starter application"
