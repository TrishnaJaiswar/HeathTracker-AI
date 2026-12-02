
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "healthtrack_rf_calibrated.joblib"
)


class HealthTrackPredictor:

    def __init__(self, model_path=MODEL_PATH):

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {model_path}"
            )

        self.artifact = joblib.load(model_path)

        required_keys = {
            "model",
            "feature_names",
            "classes",
            "metadata"
        }

        if not isinstance(self.artifact, dict):
            raise ValueError("Invalid model artifact format.")

        if not required_keys.issubset(self.artifact):
            raise ValueError("Model artifact is missing required fields.")

        self.model = self.artifact["model"]
        self.feature_names = list(self.artifact["feature_names"])
        self.classes = list(self.artifact["classes"])
        self.metadata = self.artifact["metadata"]

        # Validate model schema
        if len(self.feature_names) != 132:
            raise ValueError("Expected exactly 132 symptom features.")

        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("Duplicate feature names detected.")

        if len(self.classes) != 41:
            raise ValueError("Expected exactly 41 disease classes.")

        if len(set(self.classes)) != len(self.classes):
            raise ValueError("Duplicate class names detected.")

        if hasattr(self.model, "n_features_in_"):
            if self.model.n_features_in_ != len(self.feature_names):
                raise ValueError("Model feature count mismatch.")

        if hasattr(self.model, "classes_"):
            if list(self.model.classes_) != self.classes:
                raise ValueError("Model class schema mismatch.")

    def validate_symptoms(self, symptoms):

        if not isinstance(symptoms, (list, tuple, set)):
            raise TypeError("Symptoms must be provided as a list.")

        if not symptoms:
            raise ValueError("Please select at least one symptom.")

        selected = list(symptoms)

        if not all(isinstance(item, str) for item in selected):
            raise TypeError("Every symptom must be a string.")

        selected = list(dict.fromkeys(selected))

        unknown = set(selected) - set(self.feature_names)

        if unknown:
            raise ValueError(
                f"Unknown symptoms: {sorted(unknown)}"
            )

        return selected

    def predict(self, symptoms):

        selected = self.validate_symptoms(symptoms)

        # Create the complete feature vector
        input_data = pd.DataFrame(
            0,
            index=[0],
            columns=self.feature_names,
            dtype=np.int8
        )

        input_data.loc[0, selected] = 1

        # Generate model scores
        scores = self.model.predict_proba(input_data)

        if scores is None or len(scores) != 1:
            raise RuntimeError("Model returned invalid predictions.")

        scores = np.asarray(scores[0], dtype=float)

        if (
            len(scores) != len(self.classes)
            or not np.all(np.isfinite(scores))
            or np.any(scores < 0)
            or np.any(scores > 1)
            or not np.isclose(scores.sum(), 1.0, atol=1e-5)
        ):
            raise RuntimeError("Model returned invalid prediction scores.")

        # Rank predictions
        top_indices = np.argsort(scores)[::-1][:3]

        predictions = []

        for index in top_indices:

            predictions.append({
                "disease": self.classes[index],
                "score": float(scores[index])
            })

        if not predictions:
            raise RuntimeError("No usable predictions were generated.")

        return {
            "selected_symptoms": selected,
            "predictions": predictions,
            "model_name": self.metadata.get(
                "model_name",
                "Calibrated Random Forest"
            )
        }
