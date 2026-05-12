# ❤️ Heart Disease Prediction System

A Machine Learning system that predicts whether a patient is at risk of heart disease based on clinical attributes, built on the **Cleveland UCI Dataset**.

---

## 🎯 Project Overview

| Item | Detail |
|------|--------|
| Dataset | Cleveland Heart Disease - UCI Repository |
| Samples | 302 (after deduplication from 1025) |
| Features | 13 clinical attributes |
| Target | Binary: 0 = No Disease, 1 = Disease |
| Best Model | Random Forest |
| Accuracy | 85.25% |
| ROC AUC | 88.31% |

---

## 📁 Project Structure

```
heart-disease-project/
├── app.py            # Streamlit web application
├── notebook.ipynb    # Full ML pipeline (EDA → Training → Evaluation)
├── model.pkl         # Trained Random Forest model
├── scaler.pkl        # StandardScaler
├── heart.csv         # Dataset
├── requirements.txt  # Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the notebook
Open `notebook.ipynb` in Jupyter to train the model and generate `model.pkl` / `scaler.pkl`.

### 3. Launch the app
```bash
streamlit run app.py
```

App opens at `http://localhost:8501`

---

## 📊 Dataset Features

| Feature | Description |
|---------|-------------|
| age | Age in years |
| sex | 1 = Male, 0 = Female |
| cp | Chest pain type (0–3) |
| trestbps | Resting blood pressure (mmHg) |
| chol | Serum cholesterol (mg/dl) |
| fbs | Fasting blood sugar > 120 mg/dl |
| restecg | Resting ECG results (0–2) |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels (0–3) |
| thal | Thalassemia type |
| **target** | **0 = No Disease, 1 = Disease** |

---

## 🏆 Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC AUC | CV (5-fold) |
|-------|----------|-----------|--------|----------|---------|-------------|
| Logistic Regression | 77.05% | 70.37% | 89.66% | 78.79% | 83.41% | 82.13% ± 6.06% |
| **Random Forest** | **85.25%** | **81.25%** | **89.66%** | **85.25%** | **88.31%** | **82.10% ± 4.92%** |
| Gradient Boosting | 80.33% | 75.86% | 86.21% | 80.65% | 83.84% | 78.14% ± 6.72% |

**Winner: Random Forest** — highest accuracy, F1, and AUC; most stable CV performance.

---

## 🔍 Top Features (by Importance)

1. **thalach** — Max heart rate (13.0%)
2. **cp** — Chest pain type (12.6%)
3. **oldpeak** — ST depression (11.8%)
4. **thal** — Thalassemia (11.4%)
5. **ca** — Major vessels (9.6%)

---

## ⚠️ Data Notes

The raw dataset (1025 rows) contained **723 duplicate rows**. After deduplication, 302 clean samples were used — consistent with the original Cleveland dataset from UCI.

---

## ☁️ Deployment

Deploy to [Streamlit Community Cloud](https://share.streamlit.io):
1. Push project to GitHub
2. Connect repo on share.streamlit.io
3. Set main file as `app.py`

---

## ⚠️ Disclaimer

This tool is for **educational purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment.

---

## 📄 CV Description

> Built a Heart Disease Prediction System using Machine Learning on the Cleveland UCI dataset. Performed data cleaning (identifying 723 duplicate records), exploratory data analysis, and trained Logistic Regression, Random Forest, and Gradient Boosting models with 5-fold cross-validation. Random Forest achieved 85.25% accuracy and 88.31% ROC AUC. Deployed the system as an interactive Streamlit web application.
