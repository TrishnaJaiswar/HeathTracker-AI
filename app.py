
import json
from datetime import datetime, timezone

import streamlit as st
from inference import HealthTrackPredictor


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HealthTrack AI",
    page_icon="🩺",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_predictor():
    return HealthTrackPredictor()


try:
    predictor = load_predictor()
except Exception:
    st.error(
        "The prediction system could not be initialized. "
        "Please check the model installation."
    )
    st.stop()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🩺 HealthTrack AI")

st.subheader("Patient Symptom Checker")

st.write(
    "Explore possible health-condition patterns "
    "based on your selected symptoms using machine learning."
)

st.warning(
    """
    **Educational prototype only**

    This application is not a medical diagnostic tool.
    Model scores are not clinical probabilities.
    Do not use its results to self-diagnose, select treatment,
    or delay medical care. Consult a qualified healthcare
    professional about medical concerns.
    """
)

st.divider()


# --------------------------------------------------
# SYMPTOM INPUT
# --------------------------------------------------

st.header("1. Select your symptoms")

st.caption(
    "Search for symptoms and select all that apply."
)

symptoms = st.multiselect(
    "Symptoms",
    options=sorted(predictor.feature_names),
    placeholder="Search symptoms...",
    help="Select at least one symptom to generate predictions."
)

st.caption(f"Selected symptoms: {len(symptoms)}")


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button(
    "Analyze Symptoms",
    type="primary",
    use_container_width=True
):

    if not symptoms:
        st.error(
            "Please select at least one symptom before analysis."
        )

    else:
        with st.spinner("Analyzing symptom patterns..."):

            try:
                result = predictor.predict(symptoms)

                if not result.get("predictions"):
                    st.error(
                        "No usable predictions could be generated. "
                        "Please try again."
                    )
                    st.session_state.latest_result = None

                else:
                    result["timestamp"] = datetime.now(
                        timezone.utc
                    ).isoformat()

                    st.session_state.latest_result = result
                    st.session_state.history.insert(0, result)

                    st.success("Analysis completed successfully!")

            except (ValueError, TypeError) as error:
                st.error(str(error))

            except Exception:
                st.session_state.latest_result = None
                st.error(
                    "An unexpected prediction error occurred. "
                    "Please try again later."
                )


# --------------------------------------------------
# RESULTS DISPLAY
# --------------------------------------------------

result = st.session_state.latest_result

if result:

    st.divider()

    st.header("2. Prediction Results")

    st.write("Top three model-generated suggestions:")

    for rank, prediction in enumerate(
        result["predictions"],
        start=1
    ):

        st.markdown(
            f"### {rank}. {prediction['disease']}"
        )

        score = prediction["score"]

        st.progress(score)

        st.caption(
            f"Model score: {score:.2%}"
        )

    st.info(
        """
        These scores describe how the model ranked the
        selected symptom pattern. They do not represent
        the probability that you have a particular condition.
        """
    )

    st.caption(
        f"Model: {result['model_name']}"
    )

    # Download current result
    report = json.dumps(
        result,
        indent=4
    )

    st.download_button(
        label="⬇️ Download Prediction Report",
        data=report,
        file_name="healthtrack_prediction.json",
        mime="application/json",
        use_container_width=True
    )


# --------------------------------------------------
# SESSION HISTORY
# --------------------------------------------------

if st.session_state.history:

    st.divider()

    st.header("3. Recent Analysis History")

    st.caption(
        "History is stored temporarily in this browser session."
    )

    for index, item in enumerate(
        st.session_state.history,
        start=1
    ):

        with st.expander(
            f"Analysis {index} — "
            f"{item['predictions'][0]['disease']}"
        ):

            st.write(
                "**Selected symptoms:**",
                ", ".join(item["selected_symptoms"])
            )

            st.write(
                "**Top suggestion:**",
                item["predictions"][0]["disease"]
            )

            st.caption(
                f"Time: {item['timestamp']}"
            )

    history_report = json.dumps(
        st.session_state.history,
        indent=4
    )

    st.download_button(
        label="⬇️ Download Analysis History",
        data=history_report,
        file_name="healthtrack_history.json",
        mime="application/json"
    )

    if st.button("Clear Session History"):
        st.session_state.history = []
        st.session_state.latest_result = None
        st.rerun()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "HealthTrack AI | Educational Machine Learning Project"
)
