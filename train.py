"""
Loan Status Prediction Model
============================
This script implements a complete end-to-end Machine Learning pipeline to 
predict the loan status (Approved/Denied) based on applicant details.

It performs:
1. Data cleaning and preprocessing (imputation, scaling, categorical encoding).
2. Outlier detection and capping using the IQR method.
3. Feature engineering (Total Income, Loan-to-Income Ratio, EMI, and Log transforms).
4. Training a highly accurate ensemble Stacking Classifier.
5. Evaluation (Accuracy, Confusion Matrix, Classification Report).
6. Diagnostic plotting (Outlier analysis, Confusion Matrix heatmap, Feature Importance).
7. Serialization of the entire pipeline into a single pickle file for inference.
"""

import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from custom_transformers import FeatureEngineer, OutlierCapper
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

# ==========================================
# 1. CUSTOM PIPELINE TRANSFORMERS
# ==========================================


# ==========================================
# 2. MAIN EXECUTION WORKFLOW
# ==========================================

def main():
    print("--- Starting Loan Status Prediction ML Pipeline ---")
    
    # 1. Create directory for storing evaluation plots
    plots_dir = 'plots'
    os.makedirs(plots_dir, exist_ok=True)
    
    # 2. Load dataset
    dataset_path = 'loan.csv'
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset file '{dataset_path}' not found. Make sure it is in the workspace.")
        
    df = pd.read_csv(dataset_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    # 3. Save Outlier Boxplots before capping (for visualization/EDA)
    print("Generating outlier distribution plot...")
    plt.figure(figsize=(12, 5))
    
    # Before capping boxplot
    plt.subplot(1, 2, 1)
    sns.boxplot(data=df[['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount']])
    plt.title("Numerical Features (Before Outlier Capping)")
    plt.ylabel("Value")
    
    # Separate Features and Target
    X = df.drop(columns=['Loan_ID', 'Loan_Status'])
    y = df['Loan_Status'].map({'Y': 1, 'N': 0})
    
    # Train-test split (80% train, 20% test) with stratification to keep class balance
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"Split data: Train size = {X_train.shape[0]}, Test size = {X_test.shape[0]}")
    
    # 4. Define Preprocessing Pipelines
    # Numerical features that we will scale and impute
    numeric_features = [
        'ApplicantIncome_log', 'CoapplicantIncome_log', 'LoanAmount_log', 
        'Total_Income_log', 'EMI_log', 'Loan_to_Income_Ratio', 'Dependents', 'Loan_Amount_Term'
    ]
    # Categorical features that we will impute and encode
    categorical_features = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Credit_History']
    
    # Pipeline for processing numerical data
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')), # Impute missing values with median
        ('scaler', StandardScaler())                  # Scale to mean=0, std=1
    ])
    
    # Pipeline for processing categorical data
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),           # Impute missing values with mode
        ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first')) # One-hot encode (drop='first' avoids multicollinearity)
    ])
    
    # Combine both transformers into a ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    # 5. Define ML Models & Stacking Classifier
    print("Building Stacking Classifier ensemble...")
    # Base estimators
    lr = LogisticRegression(max_iter=1000, C=0.1, random_state=42)
    rf = RandomForestClassifier(n_estimators=150, max_depth=5, min_samples_leaf=2, random_state=42)
    xgb = XGBClassifier(
        n_estimators=50, 
        max_depth=3, 
        learning_rate=0.05, 
        subsample=0.8, 
        colsample_bytree=0.8, 
        random_state=42, 
        eval_metric='logloss'
    )
    
    # Stacking ensemble: uses base models predictions as features for the final estimator
    stacking_model = StackingClassifier(
        estimators=[('lr', lr), ('rf', rf), ('xgb', xgb)],
        final_estimator=LogisticRegression(random_state=42),
        cv=5
    )
    
    # 6. Build the Complete Pipeline
    full_pipeline = Pipeline(steps=[
        ('engineer', FeatureEngineer()), # Custom feature engineering
        ('capper', OutlierCapper()),     # Custom IQR outlier capping
        ('preprocessor', preprocessor),  # Missing imputation & scaling/encoding
        ('classifier', stacking_model)   # Ensembled classifier
    ])
    
    # Evaluate model stability using Stratified 5-Fold Cross Validation on the training data
    print("Evaluating model using Stratified 5-Fold Cross Validation...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(full_pipeline, X_train, y_train, cv=skf, scoring='accuracy')
    print(f"Cross-Validation Accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    
    # 7. Train the full pipeline on the entire Training Set
    print("Training final model on full training set...")
    full_pipeline.fit(X_train, y_train)
    
    # 8. Evaluate on the Hold-out Test Set
    y_pred = full_pipeline.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    
    print("\n" + "="*40)
    print(f"TEST ACCURACY: {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print("="*40)
    
    # Print Confusion Matrix and Classification Report
    conf_mat = confusion_matrix(y_test, y_pred)
    class_rep = classification_report(y_test, y_pred, target_names=['Denied (N)', 'Approved (Y)'])
    
    print("\nConfusion Matrix:")
    print(conf_mat)
    print("\nClassification Report:")
    print(class_rep)
    
    # 9. Plotting boxplot after capping (for outlier analysis)
    # We pass training data through engineer & capper steps to visualize capping effects
    temp_processed = full_pipeline.named_steps['capper'].transform(
        full_pipeline.named_steps['engineer'].transform(X_train)
    )
    plt.subplot(1, 2, 2)
    # Convert log columns back to original scale for plotting comparison
    plt.boxplot([np.expm1(temp_processed['ApplicantIncome_log']), 
                 np.expm1(temp_processed['CoapplicantIncome_log']), 
                 np.expm1(temp_processed['LoanAmount_log'])])
    plt.xticks([1, 2, 3], ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount'])
    plt.title("Numerical Features (After Outlier Capping)")
    plt.ylabel("Value (Capped)")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'outliers_before_after.png'), dpi=300)
    plt.close()
    print(f"Saved outlier comparison boxplot to '{plots_dir}/outliers_before_after.png'")
    
    # Plot Confusion Matrix Heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Denied (N)', 'Approved (Y)'], 
                yticklabels=['Denied (N)', 'Approved (Y)'])
    plt.ylabel('Actual Loan Status')
    plt.xlabel('Predicted Loan Status')
    plt.title(f'Confusion Matrix Heatmap (Accuracy: {test_acc:.4f})')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'confusion_matrix.png'), dpi=300)
    plt.close()
    print(f"Saved confusion matrix heatmap to '{plots_dir}/confusion_matrix.png'")
    
    # Plot Feature Importance (Random Forest Proxy)
    # Since StackingClassifier is a meta-model, we use the fitted Random Forest estimator 
    # from the preprocessing pipeline as a proxy to understand feature importance.
    preprocessed_X_train = preprocessor.transform(
        full_pipeline.named_steps['capper'].transform(
            full_pipeline.named_steps['engineer'].transform(X_train)
        )
    )
    # Get categorical feature names after one-hot encoding
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_cols = cat_encoder.get_feature_names_out(categorical_features).tolist()
    all_features = numeric_features + cat_cols
    
    # Fit a simple RF proxy to estimate feature importances
    rf_proxy = RandomForestClassifier(n_estimators=150, max_depth=5, min_samples_leaf=2, random_state=42)
    rf_proxy.fit(preprocessed_X_train, y_train)
    importances = rf_proxy.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[indices][:10], y=[all_features[i] for i in indices][:10], hue=[all_features[i] for i in indices][:10], legend=False, palette='viridis')
    plt.title("Top 10 Feature Importances (Random Forest Proxy)")
    plt.xlabel("Relative Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'feature_importance.png'), dpi=300)
    plt.close()
    print(f"Saved feature importance plot to '{plots_dir}/feature_importance.png'")
    
    # 10. Save the Trained Model Pipeline
    model_filename = 'loan_model_pipeline.pkl'
    with open(model_filename, 'wb') as file:
        pickle.dump(full_pipeline, file)
    print(f"\nSuccessfully saved full ML pipeline to '{model_filename}'")
    print("\n--- ML Training Pipeline Completed Successfully ---")


# ==========================================
# 3. HOW TO USE THE SAVED MODEL FOR INFERENCE
# ==========================================
"""
To use the saved model pipeline in another script:

import pickle
import pandas as pd

# 1. Load the model
with open('loan_model_pipeline.pkl', 'rb') as file:
    model = pickle.load(file)

# 2. Prepare new data as a pandas DataFrame (exact raw columns, minus Loan_ID and Loan_Status)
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

# 3. Predict status (0 = Denied, 1 = Approved)
prediction = model.predict(new_application)
probability = model.predict_proba(new_application)[:, 1]

print("Approval prediction:", "Approved" if prediction[0] == 1 else "Denied")
print(f"Probability of approval: {probability[0]*100:.2f}%")
"""

if __name__ == '__main__':
    main()
