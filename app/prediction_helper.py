
import pandas as pd
import joblib
from pathlib import Path


# Load Model and Scaler Artifacts
BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

model_young = joblib.load(ARTIFACT_DIR / "model_young.joblib")
model_adult = joblib.load(ARTIFACT_DIR / "model_adult.joblib")

scaler_young = joblib.load(ARTIFACT_DIR / "scaler_young.joblib")
scaler_adult = joblib.load(ARTIFACT_DIR / "scaler_adult.joblib")


# Calculate Normalized Risk Score
def calculate_normalized_risk(medical_history):

    risk_scores = {
        "diabetes": 6,
        "heart disease": 8,
        "high blood pressure": 6,
        "thyroid": 5,
        "no disease": 0,
        "none": 0
    }

    diseases = medical_history.lower().split(" & ")

    total_risk_score = sum(
        risk_scores.get(disease, 0)
        for disease in diseases
    )

    max_score = 14
    min_score = 0

    normalized_risk_score = (
        total_risk_score - min_score
    ) / (max_score - min_score)

    return normalized_risk_score


# Preprocess User Input
def preprocess_input(input_dict):

    expected_columns = [
        'age',
        'number_of_dependants',
        'income_level',
        'income_lakhs',
        'insurance_plan',
        'genetical_risk',
        'normalized_risk_score',
        'gender_Male',
        'region_Northwest',
        'region_Southeast',
        'region_Southwest',
        'marital_status_Unmarried',
        'bmi_category_Obesity',
        'bmi_category_Overweight',
        'bmi_category_Underweight',
        'smoking_status_Occasional',
        'smoking_status_Regular',
        'employment_status_Salaried',
        'employment_status_Self-Employed'
    ]

    # Encoding Dictionaries
    insurance_plan_encoding = {
        'Bronze': 1,
        'Silver': 2,
        'Gold': 3
    }

    income_level_encoding = {
        '<10L': 1,
        '10L - 25L': 2,
        '> 40L': 3,
        '25L - 40L': 4
    }

    # Initialize DataFrame
    df = pd.DataFrame(
        0,
        columns=expected_columns,
        index=[0]
    )

    # Numerical Features
    df['age'] = input_dict['Age']

    df['number_of_dependants'] = (
        input_dict['Number of Dependants']
    )

    df['income_level'] = income_level_encoding[
        input_dict['Income Level']
    ]

    df['income_lakhs'] = input_dict['Income in Lakhs']

    df['insurance_plan'] = insurance_plan_encoding[
        input_dict['Insurance Plan']
    ]

    df['genetical_risk'] = input_dict['Genetical Risk']

    # Gender Encoding
    if input_dict['Gender'] == 'Male':
        df['gender_Male'] = 1

    # Region Encoding
    if input_dict['Region'] == 'Northwest':
        df['region_Northwest'] = 1

    elif input_dict['Region'] == 'Southeast':
        df['region_Southeast'] = 1

    elif input_dict['Region'] == 'Southwest':
        df['region_Southwest'] = 1

    # Marital Status Encoding
    if input_dict['Marital Status'] == 'Unmarried':
        df['marital_status_Unmarried'] = 1

    # BMI Category Encoding
    if input_dict['BMI Category'] == 'Obesity':
        df['bmi_category_Obesity'] = 1

    elif input_dict['BMI Category'] == 'Overweight':
        df['bmi_category_Overweight'] = 1

    elif input_dict['BMI Category'] == 'Underweight':
        df['bmi_category_Underweight'] = 1

    # Smoking Status Encoding
    if input_dict['Smoking Status'] == 'Occasional':
        df['smoking_status_Occasional'] = 1

    elif input_dict['Smoking Status'] == 'Regular':
        df['smoking_status_Regular'] = 1

    # Employment Status Encoding
    if input_dict['Employment Status'] == 'Salaried':
        df['employment_status_Salaried'] = 1

    elif input_dict['Employment Status'] == 'Self-Employed':
        df['employment_status_Self-Employed'] = 1

    # Medical History Risk Score
    df['normalized_risk_score'] = calculate_normalized_risk(
        input_dict['Medical History']
    )

    return df


# Handle Feature Scaling
def handle_scaling(age, df):

    if age <= 25:
        scaler_object = scaler_young

    else:
        scaler_object = scaler_adult
        

    cols_to_scale = scaler_object['cols_to_scale']
    scaler = scaler_object['scaler']

    # Scale Numerical Features
    df[cols_to_scale] = scaler.transform(
        df[cols_to_scale]
    )

    return df


# Predict Insurance Premium
def predict(input_dict):

    input_df = preprocess_input(input_dict)

    input_df = handle_scaling(
        input_dict['Age'],
        input_df
    )

    if input_dict['Age'] <= 25:
        prediction = model_young.predict(input_df)

    else:
        prediction = model_adult.predict(input_df)

    return float(prediction[0])
