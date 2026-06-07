# Insurance Premium Prediction Pipeline

This repository contains an end-to-end machine learning pipeline for predicting insurance premiums based on customer data. The project consists of a Scikit-Learn data processing and modeling pipeline, a FastAPI backend, and a Streamlit dashboard acting as a CRM interface for insurance consultants.

## Project Structure

- `train_model.py`: The machine learning pipeline script that handles data preprocessing, imputation, encoding, and training a Linear Regression model. It exports the final pipeline to `insurance_model.joblib`.
- `api_service.py`: A FastAPI web service that loads the trained model and exposes a `/predict` POST endpoint. It uses Pydantic for strong request validation.
- `dashboard.py`: A Streamlit web application that serves as the UI for insurance consultants to quickly input customer details and retrieve estimated premiums.
- `download_data.py`: Utility script to download the dataset from Kaggle.
- `.vscode/launch.json`: Configuration file providing VS Code debugging support for the FastAPI and Streamlit apps.

## Setup Instructions

### 1. Install Dependencies
This project uses `uv` for lightning-fast Python package management. 
*(If you are already running this environment, packages are already tracked via `uv.lock` and `pyproject.toml`)*.

### 2. Download Data
Ensure you have your Kaggle credentials set up if required, and run:
```bash
uv run download_data.py
```

### 3. Train the Model
Run the training script. This will read the dataset, preprocess it, train the regressor, and save `insurance_model.joblib`:
```bash
uv run train_model.py
```

### 4. Start the API Service
Start the FastAPI server. It will automatically load the trained `.joblib` model:
```bash
uv run uvicorn api_service:app --reload
```
You can view the interactive API Swagger documentation and test the endpoint directly at [http://localhost:8000/docs](http://localhost:8000/docs).

### 5. Launch the Dashboard
In a separate terminal, launch the Streamlit frontend:
```bash
uv run streamlit run dashboard.py
```
This will automatically open the interactive consultant dashboard in your default browser at `http://localhost:8501`.
