import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.linear_model import LinearRegression # Example model

# ==========================================
# 1. DEFINE YOUR COLUMN LISTS HERE
# ==========================================
# Replace these strings with your actual column names
float_cols = ['Age', 'Annual Income', 'Number of Dependents', 'Health Score', 'Previous Claims', 'Vehicle Age', 'Credit Score', 'Insurance Duration']
binary_cols = ['Gender', 'Smoking Status']
multi_cat_cols = ['Marital Status', 'Education Level', 'Occupation', 'Location', 'Policy Type', 'Customer Feedback', 'Exercise Frequency', 'Property Type']
date_cols = ['Policy Start Date']
target_col = 'Premium Amount'

# ==========================================
# 3. DEFINE THE TRANSFORMERS
# ==========================================

# A. Float Pipeline: Fill NaN with median -> Scale numbers
float_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# B. Binary Categorical Pipeline: Fill NaN with most frequent -> Encode to 0/1
binary_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    # OrdinalEncoder naturally converts 2 categories into 0.0 and 1.0
    ('ordinal', OrdinalEncoder()) 
])

# C. Multi-Categorical Pipeline: Fill NaN with 'missing' -> One-Hot Encode
multi_cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    # Using One-Hot Encode
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# ==========================================
# 4. COMBINE EVERYTHING INTO A COLUMN TRANSFORMER
# ==========================================
preprocessor = ColumnTransformer(
    transformers=[
        ('num', float_transformer, float_cols),
        ('bin', binary_transformer, binary_cols),
        ('cat', multi_cat_transformer, multi_cat_cols)
    ],
    remainder='drop' # Drops any columns not explicitly listed above
)

# ==========================================
# 5. CREATE THE FINAL MODEL PIPELINE
# ==========================================
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression()) # Swap with your preferred model
])


# ==========================================
# 6. USAGE EXAMPLE (Mock Data)
# ==========================================
if __name__ == "__main__":
    # Load the dataset
    df = pd.read_csv("data/Insurance Premium Prediction Dataset.csv")

    df = df.dropna(subset=[target_col])

    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 1. SPLIT FIRST to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. FIT THE PIPELINE on the training data ONLY
    print("Fitting the pipeline...")
    model_pipeline.fit(X_train, y_train)
    
    # 3. SCORE/PREDICT on the test data
    score = model_pipeline.score(X_test, y_test)
    print(f"Model Test Accuracy: {score:.2f}")
    
    # 4. SAVE THE MODEL
    print("Saving the model...")
    joblib.dump(model_pipeline, 'insurance_model.joblib')
    print("Model saved to insurance_model.joblib")
