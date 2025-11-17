#!/usr/bin/env python3
"""
Test script for the Student Depression Prediction API.

This script demonstrates how to use the API with various test cases.
"""

import requests
import json


def test_health_check():
    """Test the health check endpoint."""
    print("Testing health check endpoint...")
    response = requests.get("http://localhost:8000/")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}\n")
    return response.status_code == 200


def test_prediction_high_risk():
    """Test prediction with high-risk profile."""
    print("Testing prediction with HIGH RISK profile...")

    data = {
        "age": 19,
        "gender": "Female",
        "cgpa": 5.5,
        "degree": "BSc",
        "academic_pressure": 5,
        "study_satisfaction": 1,
        "profession": "Student",
        "work_study_hours": 50,
        "work_pressure": 5,
        "job_satisfaction": 2,
        "sleep_duration": "Less than 5 hours",
        "dietary_habits": "Unhealthy",
        "suicidal_thoughts": 1,
        "financial_stress": 5,
        "family_mental_history": 1,
        "city": "Mumbai"
    }

    response = requests.post(
        "http://localhost:8000/predict",
        headers={"Content-Type": "application/json"},
        json=data
    )

    print(f"Status Code: {response.status_code}")
    result = response.json()
    print(f"Response: {result}")
    print(f"Prediction: {'DEPRESSION' if result['prediction'] == 1 else 'NO DEPRESSION'}")
    print(f"Probability: {result['probability']:.2%}\n")
    return response.status_code == 200


def test_prediction_low_risk():
    """Test prediction with low-risk profile."""
    print("Testing prediction with LOW RISK profile...")

    data = {
        "age": 22,
        "gender": "Male",
        "cgpa": 8.5,
        "degree": "BTech",
        "academic_pressure": 2,
        "study_satisfaction": 4,
        "profession": "Student",
        "work_study_hours": 30,
        "work_pressure": 2,
        "job_satisfaction": 4,
        "sleep_duration": "7-8 hours",
        "dietary_habits": "Healthy",
        "suicidal_thoughts": 0,
        "financial_stress": 2,
        "family_mental_history": 0,
        "city": "Delhi"
    }

    response = requests.post(
        "http://localhost:8000/predict",
        headers={"Content-Type": "application/json"},
        json=data
    )

    print(f"Status Code: {response.status_code}")
    result = response.json()
    print(f"Response: {result}")
    print(f"Prediction: {'DEPRESSION' if result['prediction'] == 1 else 'NO DEPRESSION'}")
    print(f"Probability: {result['probability']:.2%}\n")
    return response.status_code == 200


def test_invalid_input():
    """Test with invalid input to check validation."""
    print("Testing with INVALID input (missing fields, out of range values)...")

    data = {
        "age": 200,  # Invalid: > 100
        "gender": "Female",
        "cgpa": 15.5  # Invalid: > 10
        # Missing required fields
    }

    response = requests.post(
        "http://localhost:8000/predict",
        headers={"Content-Type": "application/json"},
        json=data
    )

    print(f"Status Code: {response.status_code}")
    print(f"Expected: 422 (Unprocessable Entity)")

    if response.status_code == 422:
        errors = response.json()["detail"]
        print(f"Validation errors found: {len(errors)}")
        print("First 3 errors:")
        for error in errors[:3]:
            print(f"  - {error['loc'][-1]}: {error['msg']}")
    print()
    return response.status_code == 422


def test_model_info():
    """Test the model info endpoint."""
    print("Testing model info endpoint...")
    response = requests.get("http://localhost:8000/model/info")
    print(f"Status Code: {response.status_code}")

    if response.status_code == 200:
        info = response.json()
        print(f"Model Type: {info['model_type']}")
        print(f"Training Date: {info['training_date']}")
        print(f"Metrics:")
        print(f"  - ROC AUC: {info['metrics']['roc_auc']:.4f}")
        print(f"  - Precision: {info['metrics']['precision']:.4f}")
        print(f"  - Recall: {info['metrics']['recall']:.4f}")
        print(f"Feature Count: {info['feature_count']['total']}")
    print()
    return response.status_code == 200


def main():
    """Run all tests."""
    print("\n")
    print("Student Depression Prediction API Test Suite")
    print("\n")
    print("\nMake sure the API is running at http://localhost:8000")
    print("Start it with: uv run uvicorn src.predict.predict:app --reload\n")

    tests = [
        ("Health Check", test_health_check),
        ("High Risk Prediction", test_prediction_high_risk),
        ("Low Risk Prediction", test_prediction_low_risk),
        ("Invalid Input Validation", test_invalid_input),
        ("Model Info", test_model_info)
    ]

    results = []
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, "PASS" if success else "FAIL"))
        except requests.exceptions.ConnectionError:
            print(f"ERROR: Cannot connect to API. Is it running?\n")
            results.append((test_name, "ERROR"))
        except Exception as e:
            print(f"ERROR in {test_name}: {e}\n")
            results.append((test_name, "ERROR"))

    print("\n")
    print("Test Results Summary")
    print("\n")
    for test_name, status in results:
        symbol = "✓" if status == "PASS" else "✗" if status == "FAIL" else "!"
        print(f"{symbol} {test_name}: {status}")

    passed = sum(1 for _, status in results if status == "PASS")
    print(f"\nPassed: {passed}/{len(tests)}")


if __name__ == "__main__":
    main()