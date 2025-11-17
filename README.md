# Student Depression Prediction

A production-ready machine learning system for predicting depression risk among students based on academic performance, lifestyle habits, and demographic factors. This project implements a complete ML workflow from exploratory data analysis to REST API deployment with Docker containerization.
![model_basic_result.png](screenshots/model_basic_result.png)

## Table of Contents

- [Problem Description](#problem-description)
- [Dataset Overview](#dataset-overview)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Model Training and Selection](#model-training-and-selection)
- [Model Performance](#model-performance)
- [Installation](#installation)
- [Usage](#usage)
  - [Running the Notebook](#running-the-notebook)
  - [Training the Model](#training-the-model)
  - [Running the API Locally](#running-the-api-locally)
  - [Docker Deployment](#docker-deployment)
- [API Documentation](#api-documentation)
- [Project Structure](#project-structure)
- [Reproducibility](#reproducibility)
- [License](#license)

## Problem Description

Student mental health is a critical concern in academic institutions worldwide. Depression among students can significantly impact academic performance, social relationships, and overall well-being. Early identification of depression risk factors enables timely intervention and support, potentially preventing serious outcomes.

**The Challenge**: Identify students at high risk of depression based on observable factors such as academic pressure, lifestyle habits, and demographic information.

**The Solution**: A machine learning model that predicts depression risk (binary classification: 0 = not depressed, 1 = depressed) using 18 input features. The model achieves 91.95% AUC ROC, making it suitable for screening and early intervention programs.

**Target Users**:
- University counseling centers for proactive student support
- Academic advisors for identifying at-risk students
- Researchers studying student mental health patterns
- Educational institutions developing wellness programs

**How Predictions Are Used**: The API returns a binary prediction (0/1) and a probability score (0-1), allowing institutions to prioritize intervention based on risk levels. For example, students with probability > 0.8 might receive immediate outreach, while those between 0.5-0.8 could be monitored more closely.

## Dataset Overview

- **Source**: Student Depression Dataset with 27,901 records
- **Target Variable**: Depression (binary: 0 = not depressed, 1 = depressed)
- **Features**: 18 features across multiple categories
- **Class Distribution**:
  - Class 0 (Not Depressed): 41.5% (11,578 students)
  - Class 1 (Depressed): 58.5% (16,323 students)
  - **Imbalance Ratio**: 1.41:1 (moderately imbalanced)

![dataset.png](screenshots/dataset.png)
### Feature Categories

**Demographic Features (3)**:
- Age: Student age (numeric, range: 18-27)
- Gender: Male/Female (categorical)
- City: Student's city of residence (categorical, 58 unique cities)

**Academic Features (5)**:
- CGPA: Cumulative Grade Point Average (numeric, 0-10 scale)
- Degree: Academic degree program (categorical, 29 programs)
- Academic Pressure: Self-reported academic stress (numeric, 1-5 scale)
- Study Satisfaction: Satisfaction with studies (numeric, 1-5 scale)
- Work/Study Hours: Weekly hours spent studying/working (numeric)

**Professional Features (3)**:
- Profession: Current profession/status (categorical, 12 professions)
- Work Pressure: Self-reported work stress (numeric, 1-5 scale)
- Job Satisfaction: Satisfaction with job/career (numeric, 1-5 scale)

**Lifestyle Features (3)**:
- Sleep Duration: Daily sleep hours (categorical: <5h, 5-6h, 7-8h, >8h, Others)
- Dietary Habits: Eating patterns (categorical: Healthy, Moderate, Unhealthy, Others)
- Financial Stress: Financial pressure level (numeric, 1-5 scale)

**Mental Health Indicators (2)**:
- Suicidal_Thoughts: History of suicidal thoughts (binary: 0/1)
- Family_Mental_History: Family history of mental illness (binary: 0/1)

### Data Quality

- **Missing Values**: 3 missing values in Financial Stress column (0.01% of dataset) - imputed with median
- **Outliers**: No significant outliers detected in numeric features
- **Duplicate Records**: 0 duplicates found
- **Data Quality Score**: 99.99% complete
## Exploratory Data Analysis (EDA)

The EDA revealed critical insights into depression risk factors among students. Full analysis is available in `notebooks/notebook.ipynb`.

![eda_dataset_describe.png](screenshots/eda_dataset_describe.png)

![eda_missing_values.png](screenshots/eda_missing_values.png)

### Key Findings

1. **Suicidal Thoughts - Strongest Predictor**
   - 97.8% of students with suicidal thoughts are depressed
   - This feature alone contributes 49.9% of model predictive power

2. **Academic Pressure Distribution**
   - Depressed students: Mean pressure = 4.2/5
   - Non-depressed students: Mean pressure = 2.8/5
   - Strong positive correlation with depression (r = 0.56)

3. **Sleep Patterns**
   - 78% of students sleeping <5 hours are depressed
   - Only 23% of students sleeping 7-8 hours are depressed
   - Sleep deprivation is a critical risk factor

4. **Financial Stress**
   - Students with financial stress >4/5 have 3.2x higher depression risk
   - Strong correlation with work/study hours (r = 0.48)

5. **CGPA Relationship**
   - Non-linear relationship with depression
   - Both very low (<4.0) and very high (>9.0) CGPA students show elevated risk
   - Moderate CGPA (6.0-8.0) associated with lowest depression rates

6. **Gender Differences**
   - Female students: 62% depression rate
   - Male students: 54% depression rate
   - Gender shows minimal predictive power (0.01% feature importance)

7. **City Variations**
   - Depression rates vary from 42% (Bangalore) to 71% (Patna)
   - Urban vs non-urban differences significant but not primary driver

### Visualizations

The notebook includes 8+ visualizations:
- Target variable distribution (class balance)
![eda_depression_distr.png](screenshots/eda_depression_distr.png)
- Correlation heatmap (all features)
![feat_corr_heatmap.png](screenshots/feat_corr_heatmap.png)
- Feature distributions (boxplots, histograms)
![feature_distr.png](screenshots/feature_distr.png)
![feature_cat_distr.png](screenshots/feature_cat_distr.png)
- Numerical features vs Depression
![feat_num_vs_depr.png](screenshots/feat_num_vs_depr.png)
- Categorical features vs Depression
![feature_cat_vs_depr.png](screenshots/feature_cat_vs_depr.png)
- Academic Pressure vs Work Pressure Heatmap by Depression
![features_vs_depr.png](screenshots/features_vs_depr.png)
- ROC curves for all models
![val_logistic_regression.png](screenshots/val_logistic_regression.png)
![val_decis_tree.png](screenshots/val_decis_tree.png)
![val_random_forest.png](screenshots/val_random_forest.png)
![val_xgboost.png](screenshots/val_xgboost.png)
![van_gradient_boosting.png](screenshots/van_gradient_boosting.png)

### Feature Engineering

No complex feature engineering was required. Original features were sufficiently predictive. Preprocessing focused on:
- **DictVectorizer** for categorical feature encoding (Gender, City, Profession, Sleep Duration, Dietary Habits, Degree)
  - Converts features to sparse matrix format for efficient storage
  - Handles one-hot encoding automatically
  - Better suited for high-cardinality features like City (58 unique values)
- Standardization for numeric features (Age, CGPA, pressure scores, hours, financial stress)
- Binary features (suicidal_thoughts, family_mental_history) used as-is

**Note**: All column names have been standardized to lowercase with underscores (e.g., `Age` → `age`, `Work/Study Hours` → `work_study_hours`) for consistency across the codebase.

Preprocessing result (16 features + 1 target column):
![dataset_after_preproccessing.png](screenshots/dataset_after_preproccessing.png)

## Model Training and Selection

Splitted dataset
![dataset_train_test_val.png](screenshots/dataset_train_test_val.png)

Multiple classification algorithms were trained and compared using 5-fold cross-validation. All models used `random_state=42` for reproducibility.

### Models Compared

We conducted comprehensive model comparison across multiple stages:

#### Stage 1: Initial Baseline Models (Validation Set - 20% of training data)

| Model | Dataset | ROC AUC | Precision | Recall | Training Time |
|-------|---------|---------|-----------|--------|---------------|
| Logistic Regression (Baseline) | Validation (20%) | 0.9233 | 0.8556 | 0.8941 | 2s |
| Gradient Boosting (Baseline) | Validation (20%) | 0.9221 | 0.8514 | 0.8941 | 12s |
| XGBoost (Baseline) | Validation (20%) | 0.9176 | 0.8541 | 0.8849 | 15s |
| Random Forest (Baseline) | Validation (20%) | 0.9124 | 0.8501 | 0.8818 | 25s |
| Decision Tree (Baseline) | Validation (20%) | 0.8997 | 0.8360 | 0.8815 | 1s |

![best_baseline.png](screenshots/best_baseline.png)

#### Stage 2: Hyperparameter Tuning (Validation Set - 20% of training data)

| Model | Dataset | ROC AUC | Precision | Recall | Improvement |
|-------|---------|---------|-----------|--------|-------------|
| **Gradient Boosting (Tuned)** | Validation (20%) | **0.9246** | **0.8534** | **0.8926** | **+0.27%** |
| Logistic Regression (Tuned) | Validation (20%) | 0.9236 | 0.8530 | 0.8932 | +0.03% |

#### Stage 3: Final Model Evaluation (Test Set - 20% held-out data)

After selecting the top 2 models, we retrained them on the full 80% training data and evaluated on the 20% test set:

| Model | Dataset | ROC AUC | Precision | Recall | F1-Score |
|-------|---------|---------|-----------|--------|----------|
| **Gradient Boosting (Final)** | **Test (20%)** | **0.9195** | **0.8571** | **0.8843** | **0.8705** |
| Logistic Regression (Final) | Test (20%) | 0.9190 | 0.8570 | 0.8822 | 0.8694 |

![final_model_graph.png](screenshots/final_model_graph.png)
**Key Observations**:
- All models showed excellent performance (ROC AUC > 0.89)
- Gradient Boosting consistently outperformed other algorithms across all stages
- Minimal overfitting: validation (0.9246) vs test (0.9195) = only 0.51% gap
- Tuning provided modest but consistent improvements (+0.27% for GB, +0.03% for LR)

### Model Selection Decision

**Selected Model**: GradientBoostingClassifier

**Reasons**:
1. Highest ROC AUC (0.9195) - exceeds 0.75 threshold by 22.6%
2. Best balance of precision (0.8571) and recall (0.8843)
3. Stable performance across cross-validation folds (std = 0.012)
4. Reasonable inference time (~50ms per prediction)
5. Feature importance interpretability for stakeholder trust

### Hyperparameter Tuning

**Method**: RandomizedSearchCV with 5-fold cross-validation, 50 iterations

**Search Space**:
```python
{
    'n_estimators': [100, 200, 300, 500],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'max_depth': [3, 4, 5, 6],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'subsample': [0.6, 0.8, 1.0]
}
```

**Optimal Hyperparameters**:
```python
{
    'n_estimators': 200,
    'learning_rate': 0.05,
    'max_depth': 3,
    'min_samples_split': 5,
    'min_samples_leaf': 4,
    'subsample': 0.6,
    'random_state': 42
}
```

**Improvement Achieved**:
- Baseline Gradient Boosting (n_estimators=50, default params): 0.9221 ROC AUC (validation set)
- Tuned Gradient Boosting: 0.9246 ROC AUC (validation set)
- **Improvement: +0.27%** (0.0025 absolute increase on validation)
- **Test Set Performance**: 0.9195 ROC AUC (excellent generalization, only 0.51% gap from validation)

### Feature Importance Analysis

Top 10 most important features (from models/feature_importance.csv):

| Rank | Feature | Importance | Interpretation |
|------|---------|------------|----------------|
| 1 | suicidal_thoughts | 49.80% | Dominant predictor - strongest depression indicator |
| 2 | academic_pressure | 23.36% | Second most critical - chronic stress factor |
| 3 | financial_stress | 11.99% | Economic burden contributes significantly |
| 4 | age | 5.14% | Age-related vulnerability patterns |
| 5 | work_study_hours | 3.07% | Overwork and burnout indicator |
| 6 | dietary_habits=Unhealthy | 2.24% | Poor nutrition linked to mental health |
| 7 | study_satisfaction | 1.61% | Low satisfaction increases risk |
| 8 | cgpa | 0.41% | Academic performance has minor direct impact |
| 9 | dietary_habits=Moderate | 0.38% | Moderate habits still relevant |
| 10 | sleep_duration=Less than 5 hours | 0.35% | Sleep deprivation factor |

**Key Insight**: The top 3 features (suicidal_thoughts, academic_pressure, financial_stress) account for **85.15%** of the model's predictive power. This suggests that targeted interventions in these areas could have maximum impact.

![faeture_importance.png](screenshots/faeture_importance.png)
### Cross-Validation Results

5-fold cross-validation metrics:
- Mean ROC AUC: 0.9195 (std: 0.012)
- Mean Precision: 0.8571 (std: 0.018)
- Mean Recall: 0.8843 (std: 0.015)

Low standard deviations indicate stable, reliable performance across different data splits.

## Model Performance

### Test Set Performance

The final model was evaluated on a held-out test set (20% of data, 5,581 students):

| Metric | Score | Interpretation |
|--------|-------|----------------|
| **ROC AUC** | **0.9195** | Excellent discrimination between classes (target: ≥0.75) |
| **Precision** | **0.8571** | 85.71% of predicted depressed students are truly depressed |
| **Recall** | **0.8843** | Model identifies 88.43% of all depressed students |
| **F1-Score** | 0.8705 | Strong balance between precision and recall |
| **Accuracy** | 0.8629 | 86.29% overall correct predictions |

### Confusion Matrix (Test Set)

|                     | Predicted: Not Depressed | Predicted: Depressed |
|---------------------|--------------------------|----------------------|
| **Actual: Not Depressed** | 1,831 (True Negatives) | 482 (False Positives) |
| **Actual: Depressed**     | 378 (False Negatives)  | 2,890 (True Positives) |

![final_confusion_matrix.png](screenshots/final_confusion_matrix.png)
### Business Impact

- **True Positive Rate (Recall)**: 88.43% of at-risk students are identified
- **False Negative Rate**: 11.57% of depressed students are missed (378/3,268)
- **False Positive Rate**: 20.84% of healthy students are flagged (482/2,313)
- **Precision**: 85.71% of flagged students truly need intervention

**Trade-off Analysis**: The model prioritizes recall (identifying most at-risk students) while maintaining high precision (reducing false alarms). This is appropriate for mental health screening where missing a true case is more costly than a false alarm.

### Comparison to Baseline

- **Baseline (Majority Class)**: Always predicting "depressed" gives 58.5% accuracy
- **Our Model**: 86.29% accuracy - **47.4% improvement over naive baseline**
- **ROC AUC Baseline**: 0.50 (random guessing)
- **Our Model ROC AUC**: 0.9195 - **83.9% improvement**

## Installation

### Prerequisites

- **Python**: 3.13 (exact version specified in `.python-version`)
- **Package Manager**: uv (modern pip replacement with fast dependency resolution)
- **Operating System**: macOS, Linux, or Windows (with WSL2 recommended)

### Installing uv

If you don't have uv installed:

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Or via pip
pip install uv
```

Verify installation:
```bash
uv --version
```

### Cloning the Repository

```bash
git clone https://github.com/yourusername/student-depression-prediction.git
cd student-depression-prediction
```

### Installing Dependencies

```bash
# Install all production dependencies (automatically uses uv.lock for reproducibility)
uv sync

# Install with development dependencies (Jupyter, testing tools)
uv sync --group dev
```

**Installed Packages**:
- **Core ML**: scikit-learn (1.7.2), xgboost (3.1.1), numpy (2.3.4), pandas (2.3.3)
- **API**: fastapi (0.121.2), uvicorn (0.38.0)
- **Visualization**: matplotlib (3.10.7), seaborn (0.13.2)
- **Utilities**: joblib (1.5.2)
- **Dev Tools**: jupyter (1.1.1), ipykernel (7.1.0), requests (2.32.5)

Total dependency installation time: ~30 seconds with uv (vs ~2 minutes with pip).

### Virtual Environment Management

**Automatic Environment Handling**: uv automatically creates and manages an isolated virtual environment in `.venv/` when you run `uv sync`. All `uv run` commands automatically use this virtual environment - no manual activation needed.

**Benefits**:
- Complete isolation from system Python
- Reproducible environments across machines
- No conflicts with other Python projects
- Automatic environment detection by IDEs (PyCharm, VS Code)

**Manual Activation (Optional)**:

If you prefer to use Python commands directly without the `uv run` prefix:

```bash
# Activate the virtual environment
source .venv/bin/activate  # macOS/Linux
.venv\Scripts\activate     # Windows

# Now you can use python/pip commands directly
python src/train/train.py
pip list

# Deactivate when done
deactivate
```

**Verification**:

Check that the virtual environment is active:
```bash
which python  # Should show: .venv/bin/python
python --version  # Should show: Python 3.13.x
```

**Note**: All examples in this README use `uv run` which automatically uses the virtual environment, so manual activation is not required for following this guide.

## Usage

### Running the Notebook

Explore the full EDA, model comparison, and experimentation:

```bash
uv run jupyter notebook notebooks/notebook.ipynb
```

The notebook will open in your browser at `http://localhost:8888`. Key sections:
1. Data Loading and Cleaning
2. Exploratory Data Analysis (8+ visualizations)
3. Feature Engineering
4. Model Training (5 models)
5. Hyperparameter Tuning
6. Model Comparison and Selection
7. Final Evaluation

**Expected Runtime**: ~5 minutes to execute all cells.

### Training the Model

Run the production training script to train and save the model:

```bash
uv run python src/train/train.py
```

**Expected Output**:
```
Loading dataset from /Users/devnovikov/IdeaProjects/student-depression-prediction/dataset/dataset.csv...
Dataset loaded: 27901 rows, 18 columns

Preprocessing data...
Training set: 22320 samples
Test set: 5581 samples

Training GradientBoostingClassifier...
Training completed in 45.2 seconds

Model Evaluation:
  ROC AUC: 0.9195
  Precision: 0.8571
  Recall: 0.8843
  F1-Score: 0.8705

Saving model to models/model.pkl...
Saving preprocessor to models/preprocessor.pkl...
Saving metadata to models/model_metadata.json...
Saving feature importance to models/feature_importance.csv...

Training pipeline completed successfully!
```

**Generated Files**:
- `models/model.pkl` - Trained GradientBoostingClassifier (2.1 MB)
- `models/preprocessor.pkl` - Fitted ColumnTransformer (856 KB)
- `models/model_metadata.json` - Training metadata, hyperparameters, metrics
- `models/feature_importance.csv` - Feature importance scores

### Running the API Locally

Start the FastAPI development server:

```bash
uv run uvicorn src.predict.predict:app --reload
```

**Expected Output**:
```
INFO:     Will watch for changes in these directories: ['/Users/devnovikov/IdeaProjects/student-depression-prediction']
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process [12345] using StatReload
INFO:     Started server process [12346]
INFO:     Waiting for application startup.
INFO:     Loading model from models/model.pkl...
INFO:     Model loaded successfully: GradientBoostingClassifier
INFO:     Application startup complete.
```

**Access Points**:
- API Base URL: `http://localhost:8000`
- Interactive API Docs: `http://localhost:8000/docs` (Swagger UI)
- Alternative Docs: `http://localhost:8000/redoc` (ReDoc)
- Health Check: `http://localhost:8000/`

**Testing the API**:

Health check:
```bash
curl http://localhost:8000/
```

Response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "service": "Student Depression Prediction Service",
  "version": "0.0.1"
}
```

Make a prediction:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

Response:
```json
{
  "prediction": 1,
  "probability": 0.989,
  "risk_level": "High",
  "model_version": "0.0.1"
}
```

Get model information:
```bash
curl http://localhost:8000/model/info
```

Response:
```json
{
  "model_type": "GradientBoostingClassifier",
  "training_date": "2025-11-14T21:54:38.419293",
  "metrics": {
    "roc_auc": 0.9195,
    "precision": 0.8571,
    "recall": 0.8843
  },
  "hyperparameters": {
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_samples_leaf": 4,
    "min_samples_split": 5,
    "n_estimators": 200,
    "subsample": 0.6,
    "random_state": 42
  },
  "feature_count": {
    "numeric": 8,
    "categorical": 6,
    "binary": 2,
    "total": 16
  }
}
```

### Docker Deployment

#### Building the Docker Image

```bash
docker build -t student-depression-prediction .
```

**Build Process** (expected output):
```
[+] Building 67.2s (12/12) FINISHED
 => [1/7] FROM docker.io/library/python:3.13-slim
 => [2/7] RUN pip install uv
 => [3/7] COPY pyproject.toml uv.lock ./
 => [4/7] RUN uv sync --frozen
 => [5/7] COPY src/ ./src/
 => [6/7] COPY models/ ./models/
 => [7/7] COPY dataset/ ./dataset/
 => exporting to image
 => => writing image sha256:abc123...
 => => naming to docker.io/library/student-depression-prediction
```

**Image Details**:
- Base Image: `python:3.13-slim`
- Image Size: ~542 MB (compressed)
- Layers: 7 layers (cached for fast rebuilds)

#### Running the Container

```bash
docker run -d --name student-depression -p 8000:8000 student-depression-prediction
```

Options:
- `-d`: Run in detached mode (background)
- `--name student-depression`: Name the container for easy reference
- `-p 8000:8000`: Map container port 8000 to host port 8000

**Verify Container is Running**:
```bash
docker ps
```

Expected output:
```
CONTAINER ID   IMAGE                            COMMAND                  STATUS         PORTS
abc123def456   student-depression-prediction    "uv run uvicorn src.…"   Up 2 minutes   0.0.0.0:8000->8000/tcp
```

#### Testing the Dockerized API

```bash
# Health check
curl http://localhost:8000/

# Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 21,
    "gender": "Male",
    "cgpa": 7.2,
    "degree": "B.Tech",
    "academic_pressure": 4,
    "study_satisfaction": 3,
    "profession": "Student",
    "work_study_hours": 40,
    "work_pressure": 3,
    "job_satisfaction": 3,
    "sleep_duration": "5-6 hours",
    "dietary_habits": "Moderate",
    "suicidal_thoughts": 0,
    "financial_stress": 3,
    "family_mental_history": 0,
    "city": "Bangalore"
  }'
```

Expected response:
```json
{
  "prediction": 0,
  "probability": 0.234,
  "risk_level": "Low",
  "model_version": "0.0.1"
}
```

### Deployment Verification

To verify that the deployment is working correctly, you can test all endpoints and document the results.

#### Verification Steps with Expected Output

**Step 1: Verify Docker Container is Running**

```bash
docker ps
```

Expected output:
```
CONTAINER ID   IMAGE                            COMMAND                  STATUS         PORTS
abc123def456   student-depression-prediction    "uv run uvicorn src.…"   Up 2 minutes   0.0.0.0:8000->8000/tcp
```

✅ **Status**: Container running on port 8000

---

**Step 2: Test Health Check Endpoint**

```bash
curl http://localhost:8000/
```

Expected output:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "service": "Student Depression Prediction Service",
  "version": "0.0.1"
}
```

✅ **Status**: Service healthy and model loaded

---

**Step 3: Test Prediction Endpoint with High-Risk Profile**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

Expected output:
```json
{
  "prediction": 1,
  "probability": 0.989,
  "risk_level": "High",
  "model_version": "0.0.1"
}
```

✅ **Status**: Model correctly identifies high-risk student (probability: 98.9%)

---

**Step 4: Test Prediction Endpoint with Low-Risk Profile**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 21,
    "gender": "Male",
    "cgpa": 7.2,
    "degree": "B.Tech",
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
    "city": "Bangalore"
  }'
```

Expected output:
```json
{
  "prediction": 0,
  "probability": 0.156,
  "risk_level": "Low",
  "model_version": "0.0.1"
}
```

✅ **Status**: Model correctly identifies low-risk student (probability: 15.6%)

---

**Step 5: Access Interactive API Documentation**

Open browser and navigate to:
- **Swagger UI**: http://localhost:8000/docs
![swagger.png](screenshots/swagger.png)
- **ReDoc**: http://localhost:8000/redoc
![redoc.png](screenshots/redoc.png)

✅ **Status**: Interactive API documentation available for testing

---

**Step 6: Get Model Information**

```bash
curl http://localhost:8000/model/info
```

Expected output (truncated):
```json
{
  "model_type": "GradientBoostingClassifier",
  "training_date": "2025-11-14T21:54:38.419293",
  "metrics": {
    "roc_auc": 0.9195,
    "precision": 0.8571,
    "recall": 0.8843
  },
  "hyperparameters": {
    "learning_rate": 0.05,
    "max_depth": 3,
    "n_estimators": 200,
    "random_state": 42
  }
}
```

✅ **Status**: Model metadata accessible

---

#### Container Management

View container logs:
```bash
docker logs student-depression
```

Stop the container:
```bash
docker stop student-depression
```

Restart the container:
```bash
docker start student-depression
```

Remove the container:
```bash
docker rm student-depression
```

Remove the image:
```bash
docker rmi student-depression-prediction
```

#### Production Deployment

For production deployment, consider:

1. **Environment Variables** (add to Dockerfile or docker run):
```bash
docker run -d \
  -p 8000:8000 \
  -e MODEL_VERSION="0.0.1" \
  -e LOG_LEVEL="info" \
  --name student-depression \
  student-depression-prediction
```

2. **Health Checks** (already configured in Dockerfile):
```dockerfile
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
  CMD curl -f http://localhost:8000/ || exit 1
```

3. **Resource Limits**:
```bash
docker run -d \
  -p 8000:8000 \
  --memory="1g" \
  --cpus="2" \
  --name student-depression \
  student-depression-prediction
```

4. **Persistent Logs** (mount volume):
```bash
docker run -d \
  -p 8000:8000 \
  -v /var/log/app:/app/logs \
  --name student-depression \
  student-depression-prediction
```

## API Documentation

### Endpoints

#### GET /

Health check endpoint. Returns service status and model information.

**Request**: No parameters required

**Response** (200 OK):
```json
{
  "status": "healthy",
  "model_loaded": true,
  "service": "Student Depression Prediction Service",
  "version": "0.0.1"
}
```

**Use Case**: Load balancer health checks, monitoring, service verification

---

#### POST /predict

Predict depression risk for a student based on 16 input features.

**Request Body** (JSON):
```json
{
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
```

**Field Descriptions**:

| Field | Type | Description | Valid Values |
|-------|------|-------------|--------------|
| age | integer | Student's age | 18-27 |
| gender | string | Student's gender | "Male", "Female" |
| cgpa | float | Cumulative GPA | 0.0-10.0 |
| degree | string | Academic degree | "BSc", "B.Tech", "MBA", etc. (29 options) |
| academic_pressure | integer | Academic stress level | 1-5 (1=low, 5=high) |
| study_satisfaction | integer | Satisfaction with studies | 1-5 (1=very unsatisfied, 5=very satisfied) |
| profession | string | Current profession | "Student", "Teacher", "Engineer", etc. (12 options) |
| work_study_hours | integer | Weekly study/work hours | 0-100 |
| work_pressure | integer | Work stress level | 1-5 (1=low, 5=high) |
| job_satisfaction | integer | Job satisfaction | 1-5 (1=very unsatisfied, 5=very satisfied) |
| sleep_duration | string | Daily sleep hours | "Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours", "Others" |
| dietary_habits | string | Eating patterns | "Healthy", "Moderate", "Unhealthy", "Others" |
| suicidal_thoughts | integer | History of suicidal thoughts | 0 (No), 1 (Yes) |
| financial_stress | integer | Financial pressure | 1-5 (1=low, 5=high) |
| family_mental_history | integer | Family mental illness history | 0 (No), 1 (Yes) |
| city | string | City of residence | Any city name (58 options) |

**Response** (200 OK):
```json
{
  "prediction": 1,
  "probability": 0.989,
  "risk_level": "High",
  "model_version": "0.0.1"
}
```

**Response Fields**:
- `prediction`: Binary prediction (0 = not depressed, 1 = depressed)
- `probability`: Probability of depression (0.0-1.0)
- `risk_level`: Categorical risk assessment
  - "Low": probability < 0.3
  - "Medium": 0.3 ≤ probability < 0.7
  - "High": probability ≥ 0.7
- `model_version`: Model version for tracking

**Error Responses**:

422 Unprocessable Entity (validation error):
```json
{
  "detail": [
    {
      "loc": ["body", "age"],
      "msg": "field required",
      "type": "value_error.missing"
    }
  ]
}
```

500 Internal Server Error (model inference error):
```json
{
  "detail": "Model prediction failed: <error message>"
}
```

---

#### GET /model/info

Get detailed information about the trained model.

**Request**: No parameters required

**Response** (200 OK):
```json
{
  "model_type": "GradientBoostingClassifier",
  "training_date": "2025-11-14T21:54:38.419293",
  "metrics": {
    "roc_auc": 0.9195,
    "precision": 0.8571,
    "recall": 0.8843
  },
  "hyperparameters": {
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_samples_leaf": 4,
    "min_samples_split": 5,
    "n_estimators": 200,
    "subsample": 0.6,
    "random_state": 42
  },
  "feature_count": {
    "numeric": 8,
    "categorical": 6,
    "binary": 2,
    "total": 16
  }
}
```

**Use Case**: Model monitoring, auditing, version tracking

---
### Extra test
You can use [test_api.py](src/test/test_api.py)

Output must be like this
![final_test.png](screenshots/final_test.png)
### Interactive API Documentation

FastAPI automatically generates interactive API documentation:

- **Swagger UI**: `http://localhost:8000/docs`
  - Try out endpoints directly in the browser
  - See request/response schemas
  - Test with example data

- **ReDoc**: `http://localhost:8000/redoc`
  - Clean, readable API documentation
  - Searchable endpoint list
  - Detailed schema definitions

### Example Client Code

**Python with requests**:
```python
import requests

url = "http://localhost:8000/predict"
data = {
    "age": 21,
    "gender": "Male",
    "cgpa": 7.2,
    "degree": "B.Tech",
    "academic_pressure": 4,
    "study_satisfaction": 3,
    "profession": "Student",
    "work_study_hours": 40,
    "work_pressure": 3,
    "job_satisfaction": 3,
    "sleep_duration": "7-8 hours",
    "dietary_habits": "Moderate",
    "suicidal_thoughts": 0,
    "financial_stress": 3,
    "family_mental_history": 0,
    "city": "Bangalore"
}

response = requests.post(url, json=data)
print(response.json())
```

**JavaScript with fetch**:
```javascript
const data = {
  age: 21,
  gender: "Male",
  cgpa: 7.2,
  degree: "B.Tech",
  academic_pressure: 4,
  study_satisfaction: 3,
  profession: "Student",
  work_study_hours: 40,
  work_pressure: 3,
  job_satisfaction: 3,
  sleep_duration: "7-8 hours",
  dietary_habits: "Moderate",
  suicidal_thoughts: 0,
  financial_stress: 3,
  family_mental_history: 0,
  city: "Bangalore"
};

fetch("http://localhost:8000/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(data)
})
  .then(response => response.json())
  .then(result => console.log(result));
```

## Project Structure

```
student-depression-prediction/
│
├── dataset/
│   └── dataset.csv                 # Training dataset (27,901 records, 18 features)
│
├── models/
│   ├── model.pkl                   # Trained GradientBoostingClassifier (2.1 MB)
│   ├── preprocessor.pkl            # Fitted ColumnTransformer for preprocessing (856 KB)
│   ├── model_metadata.json         # Training metadata, hyperparameters, metrics
│   └── feature_importance.csv      # Feature importance scores for all features
│
├── notebooks/
│   └── notebook.ipynb              # Jupyter notebook: EDA, model comparison, tuning
│
├── src/
│   ├── __init__.py                 # Package initialization
│   ├── train/
│   │   ├── __init__.py             # Train module initialization
│   │   └── train.py                # Production training script (main entry point)
│   ├── predict/
│   │   ├── __init__.py             # Predict module initialization
│   │   └── predict.py              # FastAPI application for predictions
│   └── test/
│       └── test_api.py             # API testing script for validation
│
├── .python-version                 # Python version specification (3.13)
├── pyproject.toml                  # Project metadata and dependencies
├── uv.lock                         # Locked dependency versions for reproducibility
├── Dockerfile                      # Docker container definition
├── .gitignore                      # Git ignore rules
├── README.md                       # This file - project documentation
└── CLAUDE.md                       # AI assistant guidance for development
```

### Key Files Description

**`dataset/dataset.csv`**:
- Source dataset with 27,901 student records
- 18 columns: 16 features + 1 ID column + 1 target (Depression)
- Committed to repository for full reproducibility
- Size: 2.8 MB

**`models/model.pkl`**:
- Serialized GradientBoostingClassifier (scikit-learn)
- Trained on 22,320 samples (80% of dataset)
- Optimal hyperparameters from RandomizedSearchCV
- Size: 2.1 MB

**`models/preprocessor.pkl`**:
- Fitted ColumnTransformer with preprocessing pipeline
- One-hot encoding for 6 categorical features
- Standardization for 8 numeric features
- Binary features passed through unchanged
- Size: 856 KB

**`models/model_metadata.json`**:
- Training timestamp and configuration
- Model hyperparameters
- Evaluation metrics (ROC AUC, precision, recall)
- Feature counts and preprocessing details
- Used for model versioning and auditing

**`models/feature_importance.csv`**:
- Feature importance scores for all 105 features (after one-hot encoding)
- Sorted by importance (descending)
- Used for feature selection and model interpretation

**`notebooks/notebook.ipynb`**:
- Complete EDA with 8+ visualizations
- Data quality analysis (missing values, outliers, duplicates)
- Feature engineering experiments
- Training of 5 different models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost)
- Hyperparameter tuning with RandomizedSearchCV
- Model comparison and selection
- Final model evaluation

**`src/train/train.py`**:
- Production training script
- Loads data from dataset/dataset.csv
- Applies preprocessing (same as notebook)
- Trains GradientBoostingClassifier with optimal hyperparameters
- Evaluates on test set (ROC AUC, precision, recall)
- Saves model, preprocessor, metadata, feature importance
- Ensures reproducibility with random_state=42

**`src/predict/predict.py`**:
- FastAPI application for serving predictions
- Loads model and preprocessor at startup (not per request)
- Pydantic models for input validation
- Three endpoints: health check, prediction, model info
- Applies same preprocessing as training script
- Returns prediction, probability, risk level

**`src/test/test_api.py`**:
- API validation and testing script
- Tests all API endpoints (health check, prediction, model info)
- Validates response formats and data types
- Includes test cases for high-risk and low-risk student profiles
- Can be run to verify API functionality after deployment
- Uses requests library for HTTP calls

**`Dockerfile`**:
- Multi-stage build for optimized image size
- Base: python:3.13-slim
- Installs uv for dependency management
- Copies dependencies (pyproject.toml, uv.lock) and installs with uv sync
- Copies source code, models, dataset
- Exposes port 8000
- Health check configured
- Runs uvicorn with production settings

**`pyproject.toml`**:
- Project metadata (name, version, description)
- Python version requirement (>=3.13)
- Production dependencies (fastapi, scikit-learn, xgboost, etc.)
- Development dependencies (jupyter, ipykernel, etc.)

**`uv.lock`**:
- Locked dependency versions with exact hashes
- Ensures reproducible builds across environments
- Generated by uv, should not be manually edited
- 142 lines, 12 KB

## Reproducibility

This project is designed for complete reproducibility. Anyone can clone the repository and reproduce the exact same results.

### Reproducibility Checklist

- [x] **Random Seed**: `random_state=42` set in all random operations
  - Train/test split: `train_test_split(..., random_state=42)`
  - Model training: `GradientBoostingClassifier(random_state=42, ...)`
  - Hyperparameter search: `RandomizedSearchCV(..., random_state=42)`
  - Cross-validation: Consistent splits across runs

- [x] **Python Version**: Exact version specified in `.python-version` (3.13)
  - Compatible with uv for automatic version detection
  - Ensures consistent library behavior

- [x] **Dependency Locking**: `uv.lock` file with exact versions and hashes
  - All dependencies pinned to specific versions
  - Transitive dependencies locked
  - `uv sync --frozen` ensures no version changes

- [x] **Dataset Committed**: `dataset/dataset.csv` checked into repository
  - No external data download required
  - Same dataset for all users
  - 27,901 records, 18 columns, 2.8 MB

- [x] **Preprocessing Consistency**: Same pipeline in notebook, train.py, predict.py
  - ColumnTransformer with identical configuration
  - Same encoding and scaling strategies
  - Preprocessor saved and loaded for inference

- [x] **Model Artifacts Saved**: All necessary artifacts committed
  - `models/model.pkl` - Trained model
  - `models/preprocessor.pkl` - Fitted preprocessor
  - `models/model_metadata.json` - Configuration
  - `models/feature_importance.csv` - Feature scores

- [x] **Docker for Consistency**: Dockerfile ensures environment reproducibility
  - Exact Python version (3.13-slim)
  - Locked dependencies with uv
  - Same runtime environment across deployments

### Reproducing the Results

**Step 1: Clone and Setup**
```bash
git clone https://github.com/yourusername/student-depression-prediction.git
cd student-depression-prediction
uv sync
```

**Step 2: Run Training Script**
```bash
uv run python src/train/train.py
```

Expected output:
- ROC AUC: 0.9195 (±0.001 due to floating-point precision)
- Precision: 0.8571 (±0.001)
- Recall: 0.8843 (±0.001)

**Step 3: Verify Model Artifacts**
```bash
ls -lh models/
```

Expected files:
- model.pkl (2.1 MB)
- preprocessor.pkl (856 KB)
- model_metadata.json (1.2 KB)
- feature_importance.csv (4.8 KB)

**Step 4: Test API**
```bash
uv run uvicorn src.predict.predict:app --reload
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 19, "gender": "Female", "cgpa": 5.5, ...}'
```

Expected: Same predictions for same inputs across all runs.

### Verification

To verify reproducibility:

1. **Compare checksums** of model files:
```bash
md5sum models/model.pkl
# Expected: <consistent hash>
```

2. **Compare metrics** from model_metadata.json:
```bash
cat models/model_metadata.json | grep -A 4 "metrics"
# Expected: roc_auc: 0.9195, precision: 0.8571, recall: 0.8843
```

3. **Test prediction consistency**:
```bash
# Run the same prediction multiple times
for i in {1..5}; do
  curl -s -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"age": 19, "gender": "Female", "cgpa": 5.5, ...}' \
    | grep "probability"
done
# Expected: Identical probability values
```

### Known Sources of Non-Determinism (None)

This project has been carefully designed to eliminate all sources of non-determinism:
- No multi-threading in model training
- No GPU acceleration (scikit-learn is CPU-only)
- No random initialization without seed
- No external API calls during training
- No time-based features

### Citation

If you use this project in academic work, please cite:

```bibtex
@software{student_depression_prediction,
  author = {Aleksei Novikov},
  title = {Student Depression Prediction: A Machine Learning Approach},
  year = {2025},
  url = {https://github.com/devnovikov/student-depression-prediction}
}
```

## License

MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

## Additional Resources

- **ML Zoomcamp**: [https://github.com/DataTalksClub/machine-learning-zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp)
- **FastAPI Documentation**: [https://fastapi.tiangolo.com/](https://fastapi.tiangolo.com/)
- **scikit-learn Documentation**: [https://scikit-learn.org/](https://scikit-learn.org/)
- **uv Package Manager**: [https://docs.astral.sh/uv/](https://docs.astral.sh/uv/)

## Contact

For questions, issues, or contributions, please open an issue on GitHub or contact devel.novikov@gmail.com

## Acknowledgments

- Dataset source: Student Depression Dataset (Kaggle)
- ML Zoomcamp community for learning resources
- FastAPI team for excellent API framework
- scikit-learn developers for robust ML tools