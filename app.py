
import pandas as pd
import joblib

from fastapi import FastAPI
from pydantic import BaseModel, Field

# STEP 1: Create FastAPI Application

app = FastAPI(
    title="Loan Prediction API",
    description="Loan Approval Prediction using Logistic Regression",
    version="1.0"
)

# STEP 2: Load Trained Model

model = joblib.load("loan_logistic_regression.pkl")


# STEP 3: Define Input Data Structure

class LoanData(BaseModel):

    ApplicantIncome: float = Field(ge=0)
    CoapplicantIncome: float = Field(ge=0)
    LoanAmount: float = Field(gt=0)

    Gender: str
    Married: str
    Dependents: str
    Education: str
    Self_Employed: str

    Loan_Amount_Term: float = Field(gt=0)
    Credit_History: float

    Property_Area: str


# STEP 4: Home Route

@app.get("/")
def home():

    return {
        "message": "Welcome to Loan Prediction API",
        "status": "API is running"
    }


# STEP 5: Prediction Route

@app.post("/predict")
def predict_loan(data: LoanData):

    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    classes = list(model.classes_)

    approval_probability = probabilities[
        classes.index("Y")
    ]

    rejection_probability = probabilities[
        classes.index("N")
    ]

    if prediction == "Y":
        result = "Loan Approved"
    else:
        result = "Loan Rejected"

    return {
        "prediction": result,
        "loan_status": prediction,
        "approval_probability": round(
            float(approval_probability) * 100, 2
        ),
        "rejection_probability": round(
            float(rejection_probability) * 100, 2
        )
    }
