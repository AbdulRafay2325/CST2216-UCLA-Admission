import logging
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from .data import CATEGORICAL, FEATURES, NUMERIC, TARGET, validate_data

LOGGER = logging.getLogger(__name__)


def build_model() -> Pipeline:
    prep = ColumnTransformer([("numeric", MinMaxScaler(), NUMERIC), ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    network = MLPClassifier(hidden_layer_sizes=(8, 4), batch_size=32, max_iter=800, early_stopping=True, random_state=2216)
    return Pipeline([("preprocess", prep), ("model", network)])


def train(frame: pd.DataFrame):
    clean = validate_data(frame)
    x_train, x_test, y_train, y_test = train_test_split(clean[FEATURES], clean[TARGET], test_size=.2, stratify=clean[TARGET], random_state=2216)
    model = build_model(); model.fit(x_train, y_train)
    accuracy = float(accuracy_score(y_test, model.predict(x_test)))
    LOGGER.info("Trained admission MLP on %d rows; accuracy=%.3f", len(clean), accuracy)
    return model, {"accuracy": accuracy, "test_rows": len(x_test)}


def predict(model: Pipeline, application: dict) -> tuple[int, float]:
    row = validate_data(pd.DataFrame([application]), require_target=False)
    probability = float(model.predict_proba(row)[0, 1])
    return int(probability >= .5), probability

