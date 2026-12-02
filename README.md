# HealthTrack AI — Patient Symptom Checker

An educational machine learning application that analyzes user-selected symptoms and returns the top three health-condition suggestions using a calibrated Random Forest classifier.

> **Disclaimer:** HealthTrack AI is an assessment prototype, not a medical diagnostic system. Its outputs and model scores must not be interpreted as clinical diagnoses or real-world disease probabilities. Always consult a qualified healthcare professional about medical concerns.

## 1. Project Overview

HealthTrack AI demonstrates how a trained machine learning model can be integrated into a user-facing application.

Users can:
- Search and select symptoms.
- Generate predictions using a trained ML model.
- View the top three predicted condition labels and associated model scores.
- Download an individual prediction report in JSON format.
- Review and download prediction history for the current session.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.10 |
| User interface | Streamlit |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Model serialization | Joblib |
| Automated testing | Pytest |

## 3. Project Structure

```text
HealthTrack-AI/
│
├── app.py
├── inference.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── healthtrack_rf_calibrated.joblib
│
└── tests/
    └── test_inference.py
```

- `app.py`: Streamlit user interface, results display, session history and report downloads.
- `inference.py`: Model loading, input validation, feature preparation and prediction logic.
- `models/`: Serialized trained model artifact.
- `tests/`: Automated tests for inference and validation.

## 4. Dataset

The project uses the Kaggle dataset:

[Disease Prediction Using Machine Learning](https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning)

The original training dataset contains:
- 4,920 rows.
- 132 binary symptom features.
- One target column named `prognosis`.
- 41 disease classes.

### Data preprocessing

During data inspection, we identified:
- One completely empty column.
- 4,616 duplicate rows.
- 304 unique symptom patterns after removing duplicates.

We removed the empty column and duplicate records before splitting the data.

We also checked for conflicting target labels among identical symptom patterns and found none.

The cleaned unique-pattern dataset was divided using a stratified split:

- Training set: 243 patterns.
- Holdout set: 61 patterns.

This approach was selected to reduce the risk of duplicate symptom patterns appearing in both training and holdout sets.

**Dataset limitation:** The dataset is small in terms of unique patterns and highly structured. Its performance does not establish real-world medical reliability.

The supplied Kaggle testing file was inspected but not used as independent validation because 41 of its 42 patterns overlapped with the training patterns.

## 5. Model Development

We compared multiple classification algorithms using four-fold stratified cross-validation.

| Model | Cross-validation Macro F1 |
|---|---:|
| Random Forest | 1.0000 |
| Logistic Regression | 0.9967 |
| Support Vector Machine | 0.9935 |
| Extra Trees | 0.9297 |
| Dummy Classifier | 0.0016 |

Random Forest was selected based on its strongest observed cross-validation performance.

### Random Forest configuration

```python
RandomForestClassifier(
    n_estimators=500,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
```

### Probability calibration

We applied sigmoid calibration using `CalibratedClassifierCV` to adjust the model's predicted confidence estimates.

Calibration was investigated using cross-validation rather than fitting the calibration transformation on the final holdout set.

The selected model was subsequently evaluated on the untouched 61-pattern holdout set.

### Holdout evaluation

| Metric | Result |
|---|---:|
| Accuracy | 1.0000 |
| Macro F1 | 1.0000 |
| Weighted F1 | 1.0000 |
| Log Loss | 0.1904 |
| Mean top prediction score | 0.8276 |

No incorrect predictions were observed on this holdout set.

However, each disease had only one or two holdout examples. These results should not be interpreted as evidence of clinical accuracy or generalization to real patients.

The final model artifact was retrained on all 304 unique labeled patterns after evaluation.

## 6. Application Architecture

The application follows a simple separation-of-concerns design.

1. **Streamlit interface:** Collects symptoms and displays results.
2. **Inference layer:** Validates inputs and constructs the model's feature vector.
3. **Model layer:** Generates scores for the 41 disease classes.
4. **Results layer:** Ranks predictions and supports JSON report downloads.

### Prediction workflow

1. The user selects one or more symptoms.
2. The inference layer validates the selected symptoms.
3. A 132-feature binary input vector is constructed.
4. Selected symptoms are represented by `1`; all other symptoms are represented by `0`.
5. The calibrated model generates class scores using `predict_proba()`.
6. Predictions are ranked and the top three are returned.
7. Streamlit displays the suggestions and associated model scores.

The original feature order is preserved to ensure compatibility with the trained model.

## 7. Installation and Execution

### Prerequisites

- Python 3.10 or compatible.
- Git.
- The trained model artifact.

### Clone the repository

```bash
git clone YOUR_PUBLIC_GITHUB_REPOSITORY_URL
cd HealthTrack-AI
```

Replace the repository URL with the actual public GitHub URL.

### Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Verify model placement

Make sure the trained model is located at:

```text
models/healthtrack_rf_calibrated.joblib
```

### Run the application

```powershell
streamlit run app.py
```

The application will usually be available at:

```text
http://localhost:8501
```

## 8. Automated Testing

Run the test suite:

```bash
pytest -v
```

The test suite covers:

- Model loading and expected feature/class counts.
- Successful prediction generation.
- Prediction score range and ordering.
- Empty symptom validation.
- Unknown symptom rejection.
- Invalid input type rejection.
- Non-string symptom rejection.
- Duplicate symptom handling.
- Graceful handling of an empty model response.

Current test result: **9 tests passed.**

## 9. Error Handling and Data Handling

- Empty symptom selections are rejected.
- Unknown symptom names are rejected.
- Invalid input types are rejected.
- Model artifact schema is checked during initialization.
- Unexpected prediction failures are handled by the application.
- Prediction reports can be downloaded locally as JSON.

Prediction history is held in Streamlit session state and is temporary. It is not a persistent database.

The application does not require user authentication or collect patient identity information.

## 10. Limitations and Future Improvements

Current limitations:
- The dataset contains only 304 unique symptom patterns after deduplication.
- The dataset is highly structured and may not represent real patient data.
- The model cannot establish a medical diagnosis.
- Model scores are not clinical probabilities.
- Session history is temporary.
- No clinical validation has been performed.

Potential future improvements:
- Evaluation on larger, independently collected and clinically validated datasets.
- More robust handling of unfamiliar symptom combinations.
- Improved model monitoring and evaluation.
- Persistent storage with appropriate privacy safeguards, if required.
- Clinical review before any real-world healthcare use.

## 11. AI Usage Disclosure

ChatGPT was used as an AI-assisted development tool during this assessment.

Areas where AI assistance was used:
- Discussing project architecture and implementation decisions.
- Assisting with Python inference and Streamlit application code.
- Suggesting automated test cases.
- Reviewing error-handling approaches.
- Helping structure technical documentation and README content.

Verification and changes performed:
- Dataset inspection, preprocessing and model experiments were executed in Google Colab.
- The trained model artifact was downloaded and loaded in the local Python environment.
- The inference implementation was executed and sample predictions were checked.
- The Streamlit application was launched and manually tested.
- The automated test suite was executed locally, with all nine tests passing.

AI-generated suggestions were treated as development assistance and were checked through execution and testing rather than accepted without verification.

## 12. Disclaimer

HealthTrack AI is a fictional assessment project developed for educational and demonstration purposes only.

It is not intended to diagnose, treat, prevent or predict medical conditions in real-world patients. Do not make healthcare decisions based on its outputs. Consult qualified healthcare professionals for medical advice.