"""
Predicting new, unlabelled rows with the final (refit) pipeline (week 9), and saving / loading
that pipeline so `predict.py` can predict without training (week 10).

`save_model()` writes two files: the fitted pipeline (`models/model.joblib`) and, next to it,
`models/model.json` with what is needed to use it safely later: the library versions it was saved
with, the original class labels, the raw columns it needs and the exact config it was trained with
(cleaning rules, feature lists). `load_model()` refuses a model saved with another scikit-learn,
XGBoost or category_encoders version unless told otherwise: a pickled model is only guaranteed to
work with the versions it was saved with. Only load model files you trust: loading one can run code.
"""
import json
import os
import platform
from datetime import datetime
from importlib import metadata

import joblib
import numpy as np
import pandas as pd

from src.evaluate import predicted_classes
from src.model import without_cache
from src.preprocessing import check_feature_columns, clean_dataset, split_features_target

# the packages whose objects are inside the saved file: another version may not load it, or may
# load it and predict differently
CRITICAL_PACKAGES = ["scikit-learn", "xgboost", "category_encoders", "imbalanced-learn"]
OTHER_PACKAGES = ["numpy", "pandas", "scipy", "joblib"]


def library_versions() -> dict:
    """The Python version and the installed versions of the packages a saved model depends on."""
    versions = {"python": platform.python_version()}
    for package in CRITICAL_PACKAGES + OTHER_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def required_columns(config: dict) -> list:
    """The raw columns a file to predict must have: every numeric and categorical feature and every
    column that gets a missingness flag (the target, the id and dropped columns aren't needed)."""
    prep = config["preprocessing"]
    listed = list(prep["numeric_features"]) + list(prep["categorical_features"]) + list(
        prep.get("mnar_indicator_sources") or [])
    return list(dict.fromkeys(listed))


def check_new_data_columns(df_raw: pd.DataFrame, config: dict) -> None:
    """Stops with a clear message when the file to predict lacks a column the model needs."""
    absent = [c for c in required_columns(config) if c not in df_raw.columns]
    if absent:
        raise ValueError(f"the file to predict lacks {len(absent)} column(s) the model needs: {absent}. "
                         f"Needed: {required_columns(config)}")


def metadata_path(model_path: str) -> str:
    """Where the model's information file goes: next to the model, same name, `.json`."""
    return os.path.splitext(model_path)[0] + ".json"


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


def save_model(model, path: str, config: dict, config_path: str, classes, run_id: str) -> str:
    """Saves the fitted `model` to `path` (joblib) and its information file next to it; returns the
    model path. Both files are overwritten by every run."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(without_cache(model), path)
    info = {
        "run": run_id,
        "saved": datetime.now().isoformat(timespec="seconds"),
        "config_path": config_path,
        "data": config["data"]["path"],
        "target": config["data"]["target"],
        "classes": [_plain(c) for c in classes],
        "required_columns": required_columns(config),
        "versions": library_versions(),
        "config": config,
    }
    with open(metadata_path(path), "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2, default=str)
    return path


def load_model(path: str, allow_version_mismatch: bool = False):
    """
    Loads a model saved by `save_model()` and returns (model, info, warnings). Raises a clear error
    when the model or its information file is missing, or when a package whose objects are in the
    file (scikit-learn, XGBoost, ...) has another version now than when it was saved -- unless
    `allow_version_mismatch`. Other version differences come back as warnings.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved model at {path}: run `python main.py` first (it saves the model there)")
    info_path = metadata_path(path)
    if not os.path.exists(info_path):
        raise FileNotFoundError(f"The model's information file {info_path} is missing: run `python main.py` again")
    with open(info_path, encoding="utf-8") as file:
        info = json.load(file)

    saved, now = info.get("versions", {}), library_versions()
    differences = {name: (saved.get(name), now.get(name)) for name in now if saved.get(name) != now.get(name)}
    critical = {name: pair for name, pair in differences.items() if name in CRITICAL_PACKAGES}
    if critical and not allow_version_mismatch:
        listed = ", ".join(f"{name} {old} (saved) vs {new} (installed)" for name, (old, new) in critical.items())
        raise ValueError(f"the model was saved with other library versions: {listed}. Install the saved "
                         "versions, or retrain with `python main.py` (--allow-version-mismatch to try anyway)")
    warnings = [f"{name}: saved with {old}, running {new}" for name, (old, new) in differences.items()]
    return joblib.load(path), info, warnings


def predict_new_data(pipeline, df_raw: pd.DataFrame, config: dict, threshold: float = 0.5,
                     classes=None) -> pd.DataFrame:
    """
    Scores raw, label-free rows with the fitted `pipeline`, through the same steps as the
    training data:
      - the same cleaning (`clean_dataset`), but never `drop_duplicate_rows`: every row needs
        a prediction;
      - the same feature split (`split_features_target`; there is no target, so `y` is None);
        a feature the model needs but the new file lacks stops here with a clear error;
      - the pipeline's probabilities and a prediction: for two classes, the positive class when
        its probability is >= `threshold`; for three or more, the most probable class.

    `classes` are the original labels of the class codes (`encode_target`), so predictions come
    out in the data's own labels ("yes" / "no", "High" / ...), not as codes.

    Returns one row per input row, in the input order: the id (`diagnostics.id_column`, or the
    row number when the file has none), the probability -- of the positive class for a yes/no
    target, one `probability_<class>` column per class otherwise -- and the prediction.
    """
    check_new_data_columns(df_raw, config)
    df = clean_dataset(df_raw, config["diagnostics"])
    mnar_sources = config["preprocessing"].get("mnar_indicator_sources") or []
    X, _, _ = split_features_target(df, config["data"], mnar_sources)
    try:
        check_feature_columns(X, config["preprocessing"])
    except ValueError as error:
        raise ValueError(f"The new data can't be predicted: {error}") from None

    proba = pipeline.predict_proba(X)
    codes = predicted_classes(proba, threshold)
    names = list(classes) if classes is not None else list(range(proba.shape[1]))

    id_column = config["diagnostics"].get("id_column")
    ids = df[id_column].to_numpy() if id_column and id_column in df.columns else np.arange(len(df))
    predictions = pd.DataFrame({id_column if id_column and id_column in df.columns else "row": ids})
    if proba.shape[1] == 2:
        predictions["probability"] = proba[:, 1]
    else:
        for code, name in enumerate(names):
            predictions[f"probability_{name}"] = proba[:, code]
    predictions["prediction"] = np.asarray(names, dtype=object)[codes] if classes is not None else codes
    if classes is not None and all(isinstance(n, (int, np.integer)) for n in names):
        predictions["prediction"] = predictions["prediction"].astype("int64")

    if len(predictions) != len(df_raw):
        raise AssertionError(f"{len(df_raw)} rows in, {len(predictions)} predictions out: every row needs one.")
    return predictions


def save_predictions(predictions: pd.DataFrame, path: str) -> str:
    """Writes the predictions to `path` (folder created if needed) and returns the path."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    predictions.to_csv(path, index=False)
    return path
