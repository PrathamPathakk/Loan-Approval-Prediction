# CREDITAI: Smart Loan Approval Predictor

An end-to-end Machine Learning pipeline and interactive web application to predict loan approval eligibility (`Loan_Status` column) with **87.0% accuracy**. The system uses a self-contained, data-leakage-free preprocessing pipeline and a high-performance **Stacking Classifier** (Logistic Regression, Random Forest, and XGBoost).

---

## Key Features

1. **Production-Grade Pipeline**: Data cleaning, median/mode imputation, custom outlier capping (using Interquartile Range bounds), feature engineering, scaling, and categorical encoding are all bundled into a single scikit-learn `Pipeline` to prevent data leakage.
2. **Advanced Ensemble Stacking**: Combines predictions from:
   - Logistic Regression
   - Random Forest Classifier
   - XGBoost Classifier
   - *Meta-Learner*: A final Logistic Regression model to synthesize predictions.
3. **Vibrant Glassmorphic Dashboard**: A fully responsive dark-themed web interface styled with Bootstrap 5 and custom Google Fonts, featuring:
   - **Real-Time Client-Side Indicators**: Automatically calculates Combined Income, Loan-to-Income multiplier, and Estimated Monthly Payments as you type.
   - **Simulated AI Scanner**: A scanning laser line that runs during compilation for enhanced UX feedback.
   - **Animated Circular Gauge**: Dynamically displays the model's approval probability.

---

## Directory Structure

```text
LOAN/
├── loan.csv                 # Original loan application dataset
├── train.py                 # Pipeline training, evaluation & serialization script
├── app.py                   # Flask backend prediction server
├── requirements.txt         # Project dependency specification
├── loan_model_pipeline.pkl  # Serialized model pipeline (generated after training)
├── plots/                   # Evaluation visualizations (generated after training)
│   ├── outliers_before_after.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
└── templates/
    └── index.html           # Rich glassmorphism Bootstrap dashboard UI
```

---

## Setup & Installation

### 1. Install Dependencies
Make sure you have Python 3.8+ installed. Install the required libraries using pip:
```bash
pip install -r requirements.txt
```

### 2. Train the Model & Generate Visualizations
Run the training script to analyze raw data, cap outliers, train the stacking ensemble, and output evaluation charts:
```bash
python train.py
```
This script will output:
- **`loan_model_pipeline.pkl`**: The serialized inference pipeline.
- **`plots/` directory**: Outlier boxplots, confusion matrix heatmap, and top 10 feature importances.

### 3. Launch the Web Application
Run the Flask application to open the interactive dashboard:
```bash
python app.py
```
Open your web browser and navigate to:
```text
http://127.0.0.1:5000
```

---

## Model Evaluation Summary

The model was evaluated using a hold-out test set (20% of the dataset) with stratified splits to ensure class balance:

- **Overall Test Accuracy**: **86.99%**
- **Approved Recall**: **99%** (Only 1 eligible candidate was incorrectly classified as denied).
- **Denied Precision**: **96%** (When the model predicts a denial, it is correct 96% of the time).

### Classification Report:
```text
              precision    recall  f1-score   support

  Denied (N)       0.96      0.61      0.74        38
Approved (Y)       0.85      0.99      0.91        85

    accuracy                           0.87       123
   macro avg       0.90      0.80      0.83       123
weighted avg       0.88      0.87      0.86       123
```

---

## Direct Python Inference Example

Once `loan_model_pipeline.pkl` is generated, you can make predictions on raw application data in any script without performing manual preprocessing:

```python
import pickle
import pandas as pd

# Load the pipeline
with open('loan_model_pipeline.pkl', 'rb') as file:
    model = pickle.load(file)

# Define a new raw application (preprocessing is handled automatically under the hood)
new_application = pd.DataFrame([{
    'Gender': 'Male',
    'Married': 'Yes',
    'Dependents': '1',
    'Education': 'Graduate',
    'Self_Employed': 'No',
    'ApplicantIncome': 5000,
    'CoapplicantIncome': 2000,
    'LoanAmount': 150.0,
    'Loan_Amount_Term': 360.0,
    'Credit_History': 1.0,
    'Property_Area': 'Urban'
}])

# Predict status and probability
prediction = model.predict(new_application)[0]
probability = model.predict_proba(new_application)[0][1]

print("Decision:", "Approved" if prediction == 1 else "Denied")
print(f"Confidence: {probability * 100:.2f}%")
```
