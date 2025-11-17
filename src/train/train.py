#!/usr/bin/env python3
"""
Production training script for Student Depression Prediction model.

This script implements the complete training pipeline from data loading
through model evaluation and artifact saving. It uses the best model
(GradientBoostingClassifier) and hyperparameters identified during
experimentation in the notebook.

Usage:
    uv run python src/train/train.py
"""

import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def load_data(data_path: Path) -> pd.DataFrame:
    """
    Load the student depression dataset from CSV file.

    Args:
        data_path: Path to the dataset CSV file

    Returns:
        DataFrame containing the loaded data
    """
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names and categorical values to consistent format.

    This ensures consistency throughout the pipeline and prevents errors
    from inconsistent naming. Matches the standardization in Section 4.0
    of the notebook.

    Transformations:
    - Column names: lowercase, spaces→underscores, slashes→underscores
    - Categorical values: lowercase, spaces→underscores, hyphens→underscores

    Args:
        df: DataFrame with original column names

    Returns:
        DataFrame with standardized column names and values
    """
    print("\nStandardizing column names and categorical values...")

    # Standardize column names
    # Convert to lowercase and replace special characters with underscores
    df.columns = (df.columns.str.lower()
                            .str.replace(' ', '_')
                            .str.replace('/', '_')
                            .str.replace('?', '')
                            .str.strip()
                            .str.replace('_+', '_', regex=True)  # Remove multiple underscores
                            .str.strip('_'))  # Remove trailing/leading underscores
    print(f"  - Column names standardized to lowercase_with_underscores")

    # Identify categorical vs numeric columns
    categorical_columns = list(df.dtypes[df.dtypes == 'object'].index)
    numeric_columns = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]

    print(f"  - Categorical columns identified: {len(categorical_columns)}")
    print(f"  - Numeric columns identified: {len(numeric_columns)}")

    # Standardize categorical values
    for col in categorical_columns:
        df[col] = df[col].str.lower().str.replace(' ', '_').str.replace('-', '_')

    print(f"  - Categorical values standardized")

    return df


def prepare_dict_data(df: pd.DataFrame):
    """
    Convert DataFrame to list of dictionaries for DictVectorizer.

    DictVectorizer expects data in dictionary format where:
    - Each row becomes a dictionary
    - Keys are feature names
    - Values are feature values

    This is the standard for feature encoding.

    Args:
        df: DataFrame with features (no target column)

    Returns:
        List of dictionaries, one per row
    """
    return df.to_dict(orient='records')


def create_dict_vectorizer():
    """
    Create DictVectorizer for feature transformation.

    DictVectorizer automatically:
    - Detects numeric features (int/float) and passes them through unchanged
    - Detects categorical features (strings) and one-hot encodes them
    - No need to specify feature lists explicitly!
    - No StandardScaler needed (tree-based models are scale-invariant)

    Returns:
        DictVectorizer instance configured for dense output
    """
    dv = DictVectorizer(sparse=False)

    print("\nDictVectorizer created:")
    print("  - Will auto-detect numeric vs categorical features")
    print("  - Numeric features passed through as-is")
    print("  - Categorical features one-hot encoded automatically")
    print("  - No feature scaling (tree models don't need it)")

    return dv


def preprocess_data(df: pd.DataFrame):
    """
    Apply preprocessing steps matching the notebook exactly.

    Steps:
    1. Handle missing values in 'financial_stress' (fill with median)
    2. Convert binary text columns to numeric (yes/no -> 1/0)
    3. Drop unnecessary columns

    NOTE: Assumes columns are already standardized to lowercase_with_underscores.

    Args:
        df: DataFrame with standardized column names

    Returns:
        Tuple of (processed_df, feature_columns, target_column)
    """
    print("\nPreprocessing data...")

    # Handle missing values in 'financial_stress' column (after standardization)
    missing_count = df['financial_stress'].isna().sum()
    if missing_count > 0:
        median_value = df['financial_stress'].median()
        df['financial_stress'] = df['financial_stress'].fillna(median_value)
        print(f"  - Filled {missing_count} missing values in 'financial_stress' with median ({median_value})")

    # Convert binary columns from yes/no to 1/0 (after standardization)
    # "have_you_ever_had_suicidal_thoughts" -> "suicidal_thoughts"
    df['suicidal_thoughts'] = df['have_you_ever_had_suicidal_thoughts'].map({'yes': 1, 'no': 0})
    print("  - Converted 'have_you_ever_had_suicidal_thoughts' to numeric (yes=1, no=0)")

    # "family_history_of_mental_illness" -> "family_mental_history"
    df['family_mental_history'] = df['family_history_of_mental_illness'].map({'yes': 1, 'no': 0})
    print("  - Converted 'family_history_of_mental_illness' to numeric (yes=1, no=0)")

    # Drop original text columns and id column (after standardization)
    columns_to_drop = ['id', 'have_you_ever_had_suicidal_thoughts', 'family_history_of_mental_illness']
    df = df.drop(columns=columns_to_drop)
    print(f"  - Dropped columns: {columns_to_drop}")

    # Separate features and target (after standardization)
    target_column = 'depression'
    feature_columns = [col for col in df.columns if col != target_column]

    print(f"\nFinal dataset shape: {df.shape}")
    print(f"Feature columns ({len(feature_columns)}): {feature_columns}")
    print(f"Target column: {target_column}")
    print(f"Target distribution: {df[target_column].value_counts().to_dict()}")

    return df, feature_columns, target_column


def train_model(X_train, y_train):
    """
    Train GradientBoostingClassifier with DictVectorizer preprocessing.

    Uses Pipeline to combine preprocessing and model training.
    Pipeline automatically handles:
    1. Convert DataFrame to dicts
    2. DictVectorizer fit_transform (feature encoding)
    3. Model training

    Args:
        X_train: Training features (DataFrame)
        y_train: Training target

    Returns:
        Trained Pipeline (DictVectorizer + GradientBoostingClassifier)
    """
    print("\nTraining GradientBoostingClassifier with DictVectorizer...")

    # Best hyperparameters from notebook
    best_params = {
        'learning_rate': 0.05,
        'max_depth': 3,
        'min_samples_leaf': 4,
        'min_samples_split': 5,
        'n_estimators': 200,
        'subsample': 0.6,
        'random_state': 42
    }

    print("Hyperparameters:")
    for param, value in best_params.items():
        print(f"  - {param}: {value}")

    # Create pipeline combining vectorizer and model
    pipeline = Pipeline([
        ('dict_vectorizer', DictVectorizer(sparse=False)),
        ('classifier', GradientBoostingClassifier(**best_params))
    ])

    # Convert DataFrame to list of dicts
    train_dicts = prepare_dict_data(X_train)

    # Train pipeline (fit_transform happens internally)
    pipeline.fit(train_dicts, y_train)

    print(f"Pipeline trained successfully on {len(train_dicts)} samples")

    return pipeline


def evaluate_model(pipeline, X_test, y_test):
    """
    Evaluate the trained pipeline on test data.

    Pipeline handles transformation + prediction internally.

    Args:
        pipeline: Trained Pipeline (DictVectorizer + Model)
        X_test: Test features (DataFrame)
        y_test: Test target

    Returns:
        Dictionary containing evaluation metrics
    """
    print("\nEvaluating model on test set...")

    # Convert test data to dicts
    test_dicts = prepare_dict_data(X_test)

    # Pipeline handles transform + predict internally
    y_pred = pipeline.predict(test_dicts)
    y_pred_proba = pipeline.predict_proba(test_dicts)[:, 1]

    # Calculate metrics
    metrics = {
        'roc_auc': roc_auc_score(y_test, y_pred_proba),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred)
    }

    print(f"Test set size: {len(y_test)} samples")
    print("\nModel Performance Metrics:")
    print(f"  - ROC AUC Score: {metrics['roc_auc']:.4f}")
    print(f"  - Precision: {metrics['precision']:.4f}")
    print(f"  - Recall: {metrics['recall']:.4f}")

    return metrics


def save_artifacts(pipeline, metrics, models_dir: Path):
    """
    Save model artifacts to the models directory.

    Saves:
    - model.pkl: The complete Pipeline (DictVectorizer + GradientBoostingClassifier)
    - model_metadata.json: Metrics, hyperparameters, and training info
    - feature_importance.csv: Feature importance rankings

    Args:
        pipeline: Trained Pipeline (DictVectorizer + Model)
        metrics: Dictionary of evaluation metrics
        models_dir: Path to models directory
    """
    print(f"\nSaving artifacts to {models_dir}...")

    # Ensure models directory exists
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save the complete pipeline as model.pkl (for backward compatibility with predict.py)
    model_path = models_dir / 'model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"  Pipeline saved to {model_path}")

    # Save metadata (updated for DictVectorizer approach)
    metadata = {
        'model_type': 'Pipeline(DictVectorizer + GradientBoostingClassifier)',
        'training_date': datetime.now().isoformat(),
        'metrics': metrics,
        'hyperparameters': {
            'learning_rate': 0.05,
            'max_depth': 3,
            'min_samples_leaf': 4,
            'min_samples_split': 5,
            'n_estimators': 200,
            'subsample': 0.6,
            'random_state': 42
        },
        'preprocessing': {
            'approach': 'DictVectorizer',
            'description': 'Auto-detects numeric vs categorical features',
            'numeric_features': 'age, cgpa, academic_pressure, work_pressure, study_satisfaction, job_satisfaction, work_study_hours, financial_stress',
            'categorical_features': 'gender, city, profession, sleep_duration, dietary_habits, degree',
            'binary_features': 'suicidal_thoughts, family_mental_history',
            'note': 'No StandardScaler needed for tree-based models'
        },
        'random_state': 42,
        'test_size': 0.2,
        'column_standardization': 'lowercase_with_underscores'
    }

    metadata_path = models_dir / 'model_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  Metadata saved to {metadata_path}")

    # Save feature importance
    # Extract the classifier from the pipeline
    classifier = pipeline.named_steps['classifier']

    if hasattr(classifier, 'feature_importances_'):
        # Get feature names from the fitted DictVectorizer
        dict_vectorizer = pipeline.named_steps['dict_vectorizer']
        feature_names = dict_vectorizer.get_feature_names_out()

        # Create feature importance dataframe
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': classifier.feature_importances_
        }).sort_values('importance', ascending=False)

        importance_path = models_dir / 'feature_importance.csv'
        importance_df.to_csv(importance_path, index=False)
        print(f"  Feature importance saved to {importance_path}")

        # Print top 10 most important features
        print("\nTop 10 Most Important Features:")
        for idx, row in importance_df.head(10).iterrows():
            print(f"  {idx+1}. {row['feature']}: {row['importance']:.4f}")


def main():
    """
    Main training pipeline orchestrator.

    This function coordinates the entire training process:
    1. Load and preprocess data
    2. Split into train/test sets
    3. Train Pipeline (DictVectorizer + GradientBoostingClassifier)
    4. Evaluate performance
    5. Save all artifacts (pipeline, metadata, feature importance)
    """
    print("\n")
    print("STUDENT DEPRESSION PREDICTION - PRODUCTION TRAINING")
    print("\n")

    # Set paths
    project_root = Path(__file__).parent.parent.parent
    data_path = project_root / 'dataset' / 'dataset.csv'
    models_dir = project_root / 'models'

    # Load data
    df = load_data(data_path)

    # Standardize column names and categorical values (REQUIRED FIRST STEP)
    df = standardize_columns(df)

    # Preprocess data
    df, feature_columns, target_column = preprocess_data(df)

    # Split features and target
    X = df[feature_columns]
    y = df[target_column]

    # Train/test split with stratification
    print(f"\nSplitting data (80/20 with stratification, random_state=42)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  - Training set: {X_train.shape[0]} samples")
    print(f"  - Test set: {X_test.shape[0]} samples")
    print(f"  - Class distribution in training: {y_train.value_counts().to_dict()}")

    # Train model (Pipeline with DictVectorizer + Classifier)
    pipeline = train_model(X_train, y_train)

    # Evaluate model
    metrics = evaluate_model(pipeline, X_test, y_test)

    # Save artifacts
    save_artifacts(pipeline, metrics, models_dir)

    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("\nFinal Results:")
    print(f"  * ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"  * Precision: {metrics['precision']:.4f}")
    print(f"  * Recall: {metrics['recall']:.4f}")
    print(f"\nModel and artifacts saved to: {models_dir}")
    print("\nNext steps:")
    print("  1. Test the model with: uv run uvicorn src.predict.predict:app --reload")
    print("  2. Build Docker image: docker build -t student-depression-prediction .")
    print("  3. Run API service: docker run -p 8000:8000 student-depression-prediction")


if __name__ == '__main__':
    main()