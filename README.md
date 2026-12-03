# Classification App - Heart Disease Risk Predictor

**Course:** BDA700 - Health Analytics

**Project:** Milestone 2 - Machine Learning Classification App

**Group Members:** Mikhail Barabash, Daniyal Aisin

Machine Learning Classification Application deployed using Streamlit Community Cloud.

The app predicts whether a patient is likely to have heart disease from 13 clinical features, using a model trained on the **UCI Heart Disease dataset (Cleveland cohort)**.

**Live app:** https://bda700-heart-disease-project-bzysdvx6wqyewxw5tyjtc3.streamlit.app/

## Run locally

```bash
pip install -r requirements.txt
streamlit run classification_app.py
```

## Repository structure

```
BDA700-Heart-Disease-Project/
│
├── classification_app.py           # Streamlit app (user inputs, Predict button, prediction)
├── classification_model.joblib     # Trained scikit-learn pipeline
├── requirements.txt                # Packages needed to run / deploy the app
├── README.md
├── model_metrics.json              # Test-set metrics shown in the app (optional)
├── heart_disease_model_training.ipynb  # Notebook: data prep, training, evaluation, saving the model
└── heart_disease_uci.csv           # Dataset used by the notebook
```

## Model

| Item | Details |
|---|---|
| Dataset | UCI Heart Disease, Cleveland cohort (304 patients) |
| Target | `num > 0` → 1 = heart disease, 0 = no heart disease |
| Features | age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise angina, ST depression, ST slope, major vessels, thallium stress test result |
| Preprocessing | Median / most-frequent imputation, standard scaling, one-hot encoding (inside a scikit-learn `Pipeline`) |
| Model | Random Forest (selected over Logistic Regression with 5-fold cross-validation) |

**Test-set performance (61 patients):** Accuracy 90.2% · Precision 86.7% · Recall 92.9% · F1 89.7% · ROC-AUC 0.959

## How to use the app

1. Enter the patient's details in the three sections of the form.
2. Click **Predict**.
3. The app shows the predicted class and the estimated probability of heart disease.

> For educational purposes only - not a medical diagnostic tool.
