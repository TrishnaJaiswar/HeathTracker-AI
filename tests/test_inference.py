
import pytest

from inference import HealthTrackPredictor


@pytest.fixture(scope="module")
def predictor():
    return HealthTrackPredictor()


def test_model_loads_successfully(predictor):
    assert predictor.model is not None
    assert len(predictor.feature_names) == 132
    assert len(predictor.classes) == 41


def test_valid_symptoms_return_three_predictions(predictor):
    symptoms = predictor.feature_names[:5]

    result = predictor.predict(symptoms)

    assert len(result["predictions"]) == 3
    assert result["selected_symptoms"] == symptoms


def test_prediction_scores_are_valid(predictor):
    symptoms = predictor.feature_names[:5]

    result = predictor.predict(symptoms)
    scores = [
        item["score"]
        for item in result["predictions"]
    ]

    assert all(0 <= score <= 1 for score in scores)
    assert scores == sorted(scores, reverse=True)


def test_empty_symptoms_are_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict([])


def test_unknown_symptom_is_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict(["unknown_symptom"])


def test_invalid_input_type_is_rejected(predictor):
    with pytest.raises(TypeError):
        predictor.predict("fever")


def test_non_string_symptom_is_rejected(predictor):
    with pytest.raises(TypeError):
        predictor.predict(["fever", 123])


def test_duplicate_symptoms_are_removed(predictor):
    symptom = predictor.feature_names[0]

    result = predictor.predict([symptom, symptom])

    assert result["selected_symptoms"] == [symptom]


def test_empty_model_output_is_handled(predictor, monkeypatch):
    monkeypatch.setattr(
        predictor.model,
        "predict_proba",
        lambda data: []
    )

    with pytest.raises(RuntimeError):
        predictor.predict(predictor.feature_names[:5])
