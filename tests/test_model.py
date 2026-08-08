from pathlib import Path

import pandas as pd

from src.model import predict, train


PROJECT_ROOT = (
    Path(__file__).resolve().parents[1]
)

DATA_PATH = (
    PROJECT_ROOT /
    "data" /
    "Admission.csv"
)


def test_training_and_probability():

    data = pd.read_csv(DATA_PATH)

    model, metrics = train(data)

    applicant = data.drop(
        columns=["Admit_Chance"]
    ).iloc[0].to_dict()

    label, probability = predict(
        model,
        applicant
    )

    assert label in (0, 1)

    assert 0 <= probability <= 1

    assert 0 <= metrics["accuracy"] <= 1

    assert metrics["test_rows"] > 0
