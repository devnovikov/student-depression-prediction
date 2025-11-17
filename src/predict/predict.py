"""
FastAPI prediction service for student depression prediction model.

This service provides endpoints for:
- Health check (GET /)
- Depression risk prediction (POST /predict)

The service loads a trained GradientBoostingClassifier model and preprocessor
at startup and uses them to make predictions on new student data.
"""

import pickle
import json
from pathlib import Path
from typing import Dict, Any
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
import numpy as np
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)


app = FastAPI(
    title="Student Depression Prediction API",
    description="API for predicting depression risk in students based on academic and lifestyle factors",
    version="0.0.1"
)

pipeline = None
model_metadata = None


class StudentFeatures(BaseModel):
    """
    Input schema for student features.

    Validates all 16 input features required for depression prediction.
    Uses standardized lowercase_with_underscores field names.
    Aliases provided for backward compatibility with uppercase names.
    """
    # Numeric features (standardized lowercase names)
    age: int = Field(ge=10, le=100, description="Student age")
    cgpa: float = Field(ge=0.0, le=10.0, description="Cumulative Grade Point Average")
    academic_pressure: int = Field(ge=1, le=5, description="Academic pressure level (1-5)")
    work_pressure: int = Field(ge=1, le=5, description="Work pressure level (1-5)")
    study_satisfaction: int = Field(ge=1, le=5, description="Study satisfaction level (1-5)")
    job_satisfaction: int = Field(ge=1, le=5, description="Job satisfaction level (1-5)")
    work_study_hours: float = Field(ge=0, le=168, description="Weekly work/study hours")
    financial_stress: int = Field(ge=1, le=5, description="Financial stress level (1-5)")

    # Categorical features (standardized lowercase names)
    gender: str = Field(description="Gender (lowercase: male/female)")
    city: str = Field(description="City of residence (lowercase)")
    profession: str = Field(description="Current profession (lowercase)")
    sleep_duration: str = Field(description="Average sleep duration (lowercase with underscores)")
    dietary_habits: str = Field(description="Dietary habits (lowercase: healthy/moderate/unhealthy)")
    degree: str = Field(description="Degree program (lowercase)")

    # Binary features (standardized lowercase names)
    suicidal_thoughts: int = Field(ge=0, le=1, description="Presence of suicidal thoughts (0/1)")
    family_mental_history: int = Field(ge=0, le=1, description="Family history of mental illness (0/1)")

    class Config:
        populate_by_name = True
        json_schema_extra = {
            "example": {
                "age": 19,
                "gender": "female",
                "cgpa": 5.5,
                "degree": "bsc",
                "academic_pressure": 5,
                "study_satisfaction": 1,
                "profession": "student",
                "work_study_hours": 50,
                "work_pressure": 5,
                "job_satisfaction": 2,
                "sleep_duration": "less_than_5_hours",
                "dietary_habits": "unhealthy",
                "suicidal_thoughts": 1,
                "financial_stress": 5,
                "family_mental_history": 1,
                "city": "mumbai"
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for depression prediction."""
    prediction: int = Field(description="Depression prediction (0=No, 1=Yes)")
    probability: float = Field(ge=0.0, le=1.0, description="Probability of depression")
    model_version: str = Field(description="Model version")


class HealthCheckResponse(BaseModel):
    """Response schema for health check endpoint."""
    status: str = Field(description="Service health status")
    model_loaded: bool = Field(description="Whether model is loaded successfully")
    service: str = Field(description="Service name")
    version: str = Field(description="API version")


@app.on_event("startup")
async def load_model():
    """
    Load the trained pipeline at startup.
    This ensures the pipeline is loaded once, not on every request.

    The pipeline contains both DictVectorizer (preprocessing) and
    GradientBoostingClassifier (model), so only one file needs to be loaded.
    """
    global pipeline, model_metadata

    try:
        # Define paths relative to project root
        project_root = Path(__file__).parent.parent.parent
        model_path = project_root / "models" / "model.pkl"
        metadata_path = project_root / "models" / "model_metadata.json"

        # Load the pipeline (DictVectorizer + Model)
        with open(model_path, "rb") as f:
            pipeline = pickle.load(f)
        print(f"Pipeline loaded successfully from {model_path}")
        print(f"  - Pipeline steps: {list(pipeline.named_steps.keys())}")

        # Load metadata
        with open(metadata_path, "r") as f:
            model_metadata = json.load(f)
        print(f"Model metadata loaded successfully from {metadata_path}")

    except FileNotFoundError as e:
        print(f"Error: Model files not found - {e}")
        print("Please ensure model.pkl and model_metadata.json exist in the models/ directory")
        raise
    except Exception as e:
        print(f"Error loading pipeline: {e}")
        raise


@app.get("/", response_model=HealthCheckResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.

    Returns the current status of the service and whether the pipeline is loaded.
    """
    return HealthCheckResponse(
        status="healthy",
        model_loaded=(pipeline is not None),
        service="Student Depression Prediction Service",
        version="0.0.1"
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_depression(features: StudentFeatures) -> PredictionResponse:
    """
    Predict depression risk for a student.

    Takes student features as input and returns:
    - Binary prediction (0: No depression, 1: Depression)
    - Probability of depression (0.0 to 1.0)
    - Model version

    The pipeline (DictVectorizer + Model) handles all preprocessing automatically.
    Simply pass the feature dictionary and the pipeline does the rest.

    Args:
        features: StudentFeatures object containing all required student data

    Returns:
        PredictionResponse with prediction, probability, and model version

    Raises:
        HTTPException: If pipeline is not loaded or prediction fails
    """
    # Check if pipeline is loaded
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Pipeline not loaded. Please restart the service."
        )

    try:
        # Convert Pydantic model to dictionary (using standardized lowercase names)
        feature_dict = features.model_dump()

        # Pipeline expects a list of dictionaries (even for single prediction)
        # DictVectorizer will handle all preprocessing automatically:
        # - Numeric features (age, cgpa, etc.) passed through as-is
        # - Categorical features (gender, city, etc.) one-hot encoded
        # - No need to specify columns or order!
        feature_list = [feature_dict]

        # Make prediction (pipeline handles transform + predict internally)
        prediction = pipeline.predict(feature_list)[0]

        # Get probability of positive class (depression)
        probabilities = pipeline.predict_proba(feature_list)[0]
        probability = float(probabilities[1])  # Probability of class 1 (depression)

        # Return response
        return PredictionResponse(
            prediction=int(prediction),
            probability=probability,
            model_version="0.0.1"
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid input data: {str(e)}"
        )
    except Exception as e:
        print(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.get("/model/info", tags=["Model"])
async def get_model_info() -> Dict[str, Any]:
    """
    Get information about the loaded model.

    Returns model metadata including type, training metrics, and feature information.
    """
    if model_metadata is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model metadata not loaded"
        )

    return {
        "model_type": model_metadata.get("model_type"),
        "training_date": model_metadata.get("training_date"),
        "metrics": model_metadata.get("metrics"),
        "feature_count": {
            "numeric": len(model_metadata.get("preprocessing", {}).get("numeric_features", [])),
            "categorical": len(model_metadata.get("preprocessing", {}).get("categorical_features", [])),
            "binary": len(model_metadata.get("preprocessing", {}).get("binary_features", [])),
            "total": 16
        },
        "api_version": "0.0.1"
    }


if __name__ == "__main__":
    import uvicorn

    # Run the application
    uvicorn.run(
        "src.predict.predict:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )