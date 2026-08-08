import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from src.model import predict, train


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

LOGGER = logging.getLogger(__name__)


st.set_page_config(
    page_title="UCLA Admission",
    page_icon="🎓",
)

st.title("UCLA Admission Chance Classification")

st.caption(
    "Predicts whether admission chance is at least 80%. "
    "Educational use only."
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = PROJECT_ROOT / "data" / "Admission.csv"


upload = st.file_uploader(
    "Optional: upload another compatible Admission.csv",
    type="csv",
)


try:

    if upload is not None:
        data = pd.read_csv(upload)
        st.info("Using uploaded dataset.")

    else:
        if not DEFAULT_DATA.exists():
            raise FileNotFoundError(
                "data/Admission.csv was not found. "
                "Place the Week 12 Admission.csv file inside "
                "ucla-admission-app/data/."
            )

        data = pd.read_csv(DEFAULT_DATA)
        st.info(
            "Using the bundled Week 12 Admission.csv dataset."
        )


    model, metrics = train(data)


    col1, col2 = st.columns(2)

    col1.metric(
        "Holdout Accuracy",
        f"{metrics['accuracy']:.1%}"
    )

    col2.metric(
        "Test Records",
        metrics["test_rows"]
    )


    st.subheader("Applicant Information")


    with st.form("application"):

        c1, c2 = st.columns(2)


        gre_score = c1.slider(
            "GRE score",
            260,
            340,
            315
        )

        toefl_score = c2.slider(
            "TOEFL score",
            70,
            120,
            105
        )

        university_rating = c1.slider(
            "University rating",
            1,
            5,
            3
        )

        sop = c2.slider(
            "Statement of purpose",
            1.0,
            5.0,
            3.5,
            0.5
        )

        lor = c1.slider(
            "Recommendation rating",
            1.0,
            5.0,
            3.5,
            0.5
        )

        cgpa = c2.slider(
            "CGPA",
            0.0,
            10.0,
            8.5,
            0.1
        )

        research = c1.selectbox(
            "Research experience",
            [1, 0],
            format_func=lambda x: "Yes" if x else "No"
        )


        submitted = st.form_submit_button(
            "Estimate Admission Class"
        )


    if submitted:

        values = {
            "GRE_Score": gre_score,
            "TOEFL_Score": toefl_score,
            "University_Rating": university_rating,
            "SOP": sop,
            "LOR": lor,
            "CGPA": cgpa,
            "Research": research,
        }


        label, probability = predict(
            model,
            values
        )


        message = (
            "Probability of the ≥80% admission-chance class: "
            f"{probability:.1%}"
        )


        if label:
            st.success(message)
        else:
            st.warning(message)


except Exception as exc:

    LOGGER.exception(
        "UCLA admission application failed"
    )

    st.error(
        f"Could not process the data: {exc}"
    )