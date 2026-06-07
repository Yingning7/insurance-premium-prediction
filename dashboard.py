import streamlit as st
import requests

# Set page configuration
st.set_page_config(page_title="Insurance Premium Estimator", page_icon="💼", layout="wide")

st.title("💼 Insurance Premium Estimator")
st.markdown("Enter the customer's personal details below to get an instant premium estimation.")

# Define the API endpoint
API_URL = "http://localhost:8000/predict"

with st.form("customer_details_form"):
    st.subheader("Customer Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Personal Information**")
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, value=0)
        education = st.selectbox("Education Level", ["High School", "Bachelor's", "Master's", "PhD"])
        occupation = st.selectbox("Occupation", ["Unknown", "Employed", "Self-Employed", "Unemployed"])
        
    with col2:
        st.markdown("**Lifestyle & Health**")
        annual_income = st.number_input("Annual Income ($)", min_value=0, value=50000, step=1000)
        health_score = st.number_input("Health Score (0-100)", min_value=0.0, max_value=100.0, value=80.0)
        smoking_status = st.selectbox("Smoking Status", ["No", "Yes"])
        exercise = st.selectbox("Exercise Frequency", ["Rarely", "Monthly", "Weekly", "Daily"])
        location = st.selectbox("Location", ["Urban", "Suburban", "Rural"])
        property_type = st.selectbox("Property Type", ["Apartment", "House", "Condo"])

    with col3:
        st.markdown("**Insurance Details**")
        policy_type = st.selectbox("Policy Type", ["Basic", "Comprehensive", "Premium"])
        insurance_duration = st.number_input("Insurance Duration (Years)", min_value=1, max_value=50, value=1)
        vehicle_age = st.number_input("Vehicle Age (Years)", min_value=0, max_value=50, value=5)
        previous_claims = st.number_input("Previous Claims (Count)", min_value=0, value=0)
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=700)
        customer_feedback = st.selectbox("Customer Feedback (if any)", ["None", "Poor", "Average", "Good"])

    # Submit button
    st.markdown("---")
    submit_button = st.form_submit_button("Calculate Premium", type="primary", use_container_width=True)

# Handle form submission
if submit_button:
    # Prepare the payload matching the API alias expectations
    payload = {
        "Age": age,
        "Gender": gender,
        "Annual Income": annual_income,
        "Marital Status": marital_status,
        "Number of Dependents": float(dependents),
        "Education Level": education,
        "Occupation": occupation if occupation != "Unknown" else None,
        "Health Score": health_score,
        "Location": location,
        "Policy Type": policy_type,
        "Previous Claims": float(previous_claims),
        "Vehicle Age": float(vehicle_age),
        "Credit Score": credit_score,
        "Insurance Duration": float(insurance_duration),
        "Customer Feedback": customer_feedback if customer_feedback != "None" else None,
        "Smoking Status": smoking_status,
        "Exercise Frequency": exercise,
        "Property Type": property_type
    }
    
    with st.spinner("Calculating premium..."):
        try:
            # Ping the FastAPI service
            response = requests.post(API_URL, json=payload)
            
            if response.status_code == 200:
                result = response.json()
                premium = result.get("predicted_premium", 0.0)
                
                # Display the result prominently
                st.success("Prediction Successful!")
                st.metric(label="Estimated Premium", value=f"${premium:,.2f}")
            else:
                st.error(f"Error from API ({response.status_code}): {response.text}")
                
        except requests.exceptions.ConnectionError:
            st.error("Failed to connect to the API. Make sure the FastAPI server is running on localhost:8000!")
