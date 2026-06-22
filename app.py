import os
import pickle
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify
from custom_transformers import FeatureEngineer, OutlierCapper

# Import custom transformers so that pickle can reconstruct the pipeline
# This is necessary because the custom classes FeatureEngineer and OutlierCapper 
# are referenced during deserialization.
from train import FeatureEngineer, OutlierCapper

app = Flask(__name__)

# Path to the serialized model pipeline
MODEL_PATH = 'loan_model_pipeline.pkl'
model = None

# Load the model at startup
if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, 'rb') as file:
            model = pickle.load(file)
        print(f"[*] Successfully loaded ML pipeline from '{MODEL_PATH}'")
    except Exception as e:
        print(f"[!] Error loading model: {e}")
else:
    print(f"[!] Model file '{MODEL_PATH}' not found. Please run 'python train.py' first.")

@app.route('/')
def home():
    """Render the main UI form."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Accept post requests containing form fields, feed them to the 
    deserialized model pipeline, and return prediction results as JSON.
    """
    if model is None:
        return jsonify({
            'status': 'error',
            'message': 'Machine learning model is not loaded on the server. Please contact administrator.'
        }), 500
        
    try:
        # Collect values from the form request
        gender = request.form.get('Gender', 'Male')
        married = request.form.get('Married', 'No')
        dependents = request.form.get('Dependents', '0')
        education = request.form.get('Education', 'Graduate')
        self_employed = request.form.get('Self_Employed', 'No')
        
        # Numeric conversions (with fallback defaults if inputs are empty or malformed)
        try:
            applicant_income = float(request.form.get('ApplicantIncome', 0))
        except ValueError:
            applicant_income = 0.0
            
        try:
            coapplicant_income = float(request.form.get('CoapplicantIncome', 0))
        except ValueError:
            coapplicant_income = 0.0
            
        try:
            # Check if loan amount is provided, otherwise let pipeline's imputer handle it
            loan_amt_raw = request.form.get('LoanAmount', '')
            loan_amount = float(loan_amt_raw) if loan_amt_raw != '' else np.nan
        except ValueError:
            loan_amount = np.nan
            
        try:
            term_raw = request.form.get('Loan_Amount_Term', '')
            loan_term = float(term_raw) if term_raw != '' else np.nan
        except ValueError:
            loan_term = np.nan
            
        # Credit history is binary indicator: convert selected string to float (1.0 or 0.0)
        # If not provided, credit history defaults to None/NaN so pipeline can impute
        credit_hist_raw = request.form.get('Credit_History', '')
        if credit_hist_raw in ['1', '1.0', 'Yes']:
            credit_history = 1.0
        elif credit_hist_raw in ['0', '0.0', 'No']:
            credit_history = 0.0
        else:
            credit_history = np.nan
            
        property_area = request.form.get('Property_Area', 'Urban')
        
        # Build DataFrame with exact matching raw columns as the original dataset
        # (FeatureEngineer expects these exact keys)
        input_data = pd.DataFrame([{
            'Gender': gender,
            'Married': married,
            'Dependents': dependents,
            'Education': education,
            'Self_Employed': self_employed,
            'ApplicantIncome': applicant_income,
            'CoapplicantIncome': coapplicant_income,
            'LoanAmount': loan_amount,
            'Loan_Amount_Term': loan_term,
            'Credit_History': credit_history,
            'Property_Area': property_area
        }])
        
        # Generate prediction
        prediction = model.predict(input_data)[0]
        # Generate probabilities
        probabilities = model.predict_proba(input_data)[0]
        approval_prob = float(probabilities[1]) # probability of class 1 (Y)
        
        status_label = 'Approved' if prediction == 1 else 'Denied'
        
        return jsonify({
            'status': 'success',
            'prediction': int(prediction),
            'status_label': status_label,
            'probability': approval_prob,
            'details': {
                'ApplicantIncome': applicant_income,
                'CoapplicantIncome': coapplicant_income,
                'LoanAmount': loan_amount if not np.isnan(loan_amount) else 'Not Specified',
                'Loan_Amount_Term': loan_term if not np.isnan(loan_term) else 'Not Specified',
                'Credit_History': 'Good' if credit_history == 1.0 else 'Bad/No Record',
            }
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': f"An error occurred during prediction: {str(e)}"
        }), 400

if __name__ == '__main__':
    # Run server locally on default port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
