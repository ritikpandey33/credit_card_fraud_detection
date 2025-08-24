# Credit Card Fraud Detection — Ensemble ML (RandomForest & XGBoost)

This project demonstrates an internship-ready machine learning workflow for **credit card fraud detection** using **RandomForest** and **XGBoost**, with **light hyperparameter tuning**, **proper handling of class imbalance**, **clear evaluation**, and a **Streamlit app** for interactive inference.

## 📂 Project Structure
```
creditcard_fraud_ensemble/
├── notebook.ipynb         # Full end-to-end workflow (EDA → FE → Modeling → Tuning → Explainability → Export)
├── app.py                 # Streamlit app (CSV upload → predictions)
├── README.md              # This file
├── requirements.txt       # Python dependencies
└── data/
    └── creditcard.csv     # (Place dataset here; not included)
└── artifacts/             # Created by the notebook after training (model.pkl, scaler.pkl, columns.json)
```

## 📊 Dataset
Use the widely adopted **Credit Card Fraud Detection** dataset (European card transactions, anonymized V1..V28 features, `Amount`, `Time`, and target `Class`).  
- Download from Kaggle: *Credit Card Fraud Detection (2013)*.
- After download, place the file at: `./data/creditcard.csv`

> Note: The dataset is **highly imbalanced** (~0.17% fraud), so accuracy alone is misleading. We focus on **ROC-AUC**, **Precision/Recall**, and **PR curve**.

## 🚀 How to Run
### 1) Setup environment
```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Run the Notebook
Open `notebook.ipynb` and run all cells. This will:
- Perform EDA (imbalance, distributions, correlations).
- Build baseline Logistic Regression.
- Train **RandomForest** and **XGBoost** with **RandomizedSearchCV**.
- Evaluate with ROC-AUC, Precision, Recall, F1, Confusion Matrix, PR curve.
- Save the best pipeline to `./artifacts/model.pkl` and the columns to `./artifacts/columns.json`.

### 3) Run the Streamlit App
After the notebook has saved the artifacts:
```bash
streamlit run app.py
```
- Upload a CSV with the **same columns** as the training data (`Time`, `V1..V28`, `Amount`). The app will output predictions and fraud probabilities.
- You can also toggle a **threshold** to adjust precision vs recall.

## 🧠 What This Project Demonstrates
- Real-world **class-imbalance handling** with **SMOTE** (training-only) and **StratifiedKFold**.
- **Model comparison**: Logistic Regression vs RandomForest vs XGBoost.
- **Light hyperparameter tuning** using **RandomizedSearchCV**.
- **Explainability**: feature importances and optional SHAP.
- **Deployment-ready** pipeline persisted with `joblib`, consumed by **Streamlit**.

## 📝 Notes
- For reproducibility, seeds are fixed where applicable.
- The Streamlit app uses the saved **pipeline** (preprocessing + model) to ensure consistent feature handling and no leakage.
- If you want single-record manual input UI, you can add it later; CSV upload is robust and quick.

## 📣 Credits
Dataset by Andrea Dal Pozzolo et al. (2015), made available via Kaggle.
