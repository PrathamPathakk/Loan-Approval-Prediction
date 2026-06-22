
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom transformer to perform feature engineering on the loan dataset.
    This runs row-wise transformations and creates log transforms for skewed features.
    """
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        # Work on a copy of the dataframe to avoid modifying the original
        X_copy = X.copy()
        
        # Clean Dependents column: replace '3+' with 3 and cast to numeric
        if 'Dependents' in X_copy.columns:
            X_copy['Dependents'] = X_copy['Dependents'].replace('3+', 3)
            X_copy['Dependents'] = pd.to_numeric(X_copy['Dependents'], errors='coerce')
            
        # Create Total Income feature (Applicant + Coapplicant Income)
        total_income = X_copy['ApplicantIncome'] + X_copy['CoapplicantIncome']
        X_copy['Total_Income'] = total_income
        
        # Create Loan to Income Ratio
        X_copy['Loan_to_Income_Ratio'] = X_copy['LoanAmount'] / (total_income + 1)
        
        # Create EMI Estimate (LoanAmount divided by Loan_Amount_Term)
        # Defaulting missing term values to 360 (most common value) for EMI proxy calculation
        term = X_copy['Loan_Amount_Term'].fillna(360)
        X_copy['EMI'] = X_copy['LoanAmount'] / (term + 1)
        
        # Apply log transformation (np.log1p) to normalize right-skewed numerical features
        skewed_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Total_Income', 'EMI']
        for col in skewed_cols:
            if col in X_copy.columns:
                X_copy[f'{col}_log'] = np.log1p(X_copy[col])
                
        return X_copy


class OutlierCapper(BaseEstimator, TransformerMixin):
    """
    Custom transformer that detects and caps outliers in numerical features using the IQR method.
    Capping limits are learned ONLY from the training dataset to prevent data leakage.
    """
    def __init__(self, factor=1.5):
        self.factor = factor
        self.lower_bounds_ = {}
        self.upper_bounds_ = {}
        
    def fit(self, X, y=None):
        # We cap outliers on the log-transformed variables since they represent compressed distributions
        cols_to_cap = ['ApplicantIncome_log', 'CoapplicantIncome_log', 'LoanAmount_log', 'Total_Income_log', 'EMI_log']
        for col in cols_to_cap:
            if col in X.columns:
                q1 = X[col].quantile(0.25)
                q3 = X[col].quantile(0.75)
                iqr = q3 - q1
                self.lower_bounds_[col] = q1 - self.factor * iqr
                self.upper_bounds_[col] = q3 + self.factor * iqr
        return self
        
    def transform(self, X):
        X_copy = X.copy()
        for col in self.lower_bounds_:
            if col in X_copy.columns:
                # Clip values to the calculated lower and upper bounds
                X_copy[col] = np.clip(X_copy[col], self.lower_bounds_[col], self.upper_bounds_[col])
        return X_copy
