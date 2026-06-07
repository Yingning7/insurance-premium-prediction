from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import pandas as pd
import joblib
import os

# Load the trained model pipeline on startup
MODEL_PATH = "insurance_model.joblib"
if os.path.exists(MODEL_PATH):
    try:
        model_pipeline = joblib.load(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        model_pipeline = None
else:
    print(f"Warning: Model file not found at {MODEL_PATH}")
    model_pipeline = None

app = FastAPI(
    title="Insurance Premium Prediction API",
    description="API for predicting insurance premiums based on customer data."
)

class InsuranceRequest(BaseModel):
    # Using Field(alias="...") to match the column names expected by the pandas DataFrame
    Age: Optional[float] = None
    Gender: Optional[str] = None
    Annual_Income: Optional[float] = Field(default=None, alias="Annual Income")
    Marital_Status: Optional[str] = Field(default=None, alias="Marital Status")
    Number_of_Dependents: Optional[float] = Field(default=None, alias="Number of Dependents")
    Education_Level: Optional[str] = Field(default=None, alias="Education Level")
    Occupation: Optional[str] = None
    Health_Score: Optional[float] = Field(default=None, alias="Health Score")
    Location: Optional[str] = None
    Policy_Type: Optional[str] = Field(default=None, alias="Policy Type")
    Previous_Claims: Optional[float] = Field(default=None, alias="Previous Claims")
    Vehicle_Age: Optional[float] = Field(default=None, alias="Vehicle Age")
    Credit_Score: Optional[float] = Field(default=None, alias="Credit Score")
    Insurance_Duration: Optional[float] = Field(default=None, alias="Insurance Duration")
    Policy_Start_Date: Optional[str] = Field(default=None, alias="Policy Start Date")
    Customer_Feedback: Optional[str] = Field(default=None, alias="Customer Feedback")
    Smoking_Status: Optional[str] = Field(default=None, alias="Smoking Status")
    Exercise_Frequency: Optional[str] = Field(default=None, alias="Exercise Frequency")
    Property_Type: Optional[str] = Field(default=None, alias="Property Type")

    class Config:
        populate_by_name = True

@app.get("/")
def read_root():
    return {"message": "Insurance Premium Prediction API is running!"}

@app.post("/predict")
def predict_premium(request: InsuranceRequest):
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    
    # Convert request to a dictionary using by_alias to match pandas dataframe columns
    try:
        data_dict = request.model_dump(by_alias=True)
    except AttributeError:
        # Fallback for Pydantic V1
        data_dict = request.dict(by_alias=True)
    
    # Convert to DataFrame (pipeline expects a DataFrame)
    df = pd.DataFrame([data_dict])
    
    # Make prediction
    try:
        prediction = model_pipeline.predict(df)
        return {
            "predicted_premium": round(float(prediction[0]), 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
