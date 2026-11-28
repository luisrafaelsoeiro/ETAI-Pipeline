"""
Week 10: saving the model and predicting new data from the terminal (`predict.py`).

Trains COMPAS once without tuning (a few seconds), saving the model in a temporary folder
(nothing in models/ or results/ is touched), then checks `predict.py` end to end:
  1. the model file and its information file (library versions, classes, needed columns) exist;
  2. rows out = rows in for `data/compas_new_people.csv` (20 people, with a "?", a missing age,
     an unseen category and a duplicated person), in the input order, ids kept;
  3. the saved model predicts exactly what the in-memory model predicted;
  4. an input file without a column the model needs stops with a clear message (exit code 1);
  5. a model saved with another scikit-learn version is refused unless --allow-version-mismatch;
  6. a missing model file stops with a clear message;
  7. multiple imputation gives one person the same probability, alone or in a batch, every call;
  8. week 11: with the anomaly score, the fit-only drop step and the caps, still 20 rows out.

Run from the project root:
    python tests/test_predict.py          (or: python -m pytest tests)
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import main  # noqa: E402
import predict  # noqa: E402
from src.predict import metadata_path  # noqa: E402

NEW_PEOPLE = "data/compas_new_people.csv"
_TRAINED = {}


def _trained_model() -> dict:
    """Trains COMPAS once (no tuning) into a temporary folder; returns paths and the run result."""
    if not _TRAINED:
        tmp = Path(tempfile.mkdtemp(prefix="test_predict_"))
        config = yaml.safe_load(open("config.yaml", encoding="utf-8"))
        config["tuning"]["enabled"] = False
        config["output"] = {"results_dir": str(tmp / "results"), "scoreboard": str(tmp / "results" / "runs.csv"),
                            "model_path": str(tmp / "models" / "model.joblib")}
        config_path = tmp / "config_test.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            result = main.run(str(config_path))
        _TRAINED.update(tmp=tmp, config=str(config_path), model=config["output"]["model_path"], result=result)
    return _TRAINED


def _predict(*args) -> tuple:
    """Runs predict.py's main() with these arguments; returns (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = predict.main([str(a) for a in args])
    return code, out.getvalue(), err.getvalue()


def test_model_and_information_file_are_saved():
    trained = _trained_model()
    assert os.path.exists(trained["model"]), "no model file"
    info = json.load(open(metadata_path(trained["model"]), encoding="utf-8"))
    assert info["classes"] == [0, 1], info["classes"]
    assert info["versions"]["scikit-learn"] and info["versions"]["python"], info["versions"]
    assert "priors_count" in info["required_columns"] and "two_year_recid" not in info["required_columns"]
    assert info["config"]["preprocessing"]["numeric_features"], "the training config is saved with the model"


def test_rows_out_equal_rows_in():
    trained = _trained_model()
    output = trained["tmp"] / "predictions.csv"
    code, stdout, stderr = _predict(NEW_PEOPLE, output, "--config", trained["config"])
    assert code == 0, stderr
    new_people = pd.read_csv(NEW_PEOPLE)
    predictions = pd.read_csv(output)
    assert len(predictions) == len(new_people) == 20, (len(predictions), len(new_people))
    assert predictions["id"].tolist() == new_people["id"].tolist(), "ids must keep the input order"
    assert list(predictions.columns) == ["id", "probability", "prediction"], list(predictions.columns)
    assert predictions["probability"].between(0, 1).all() and predictions["prediction"].isin([0, 1]).all()
    # rows 14 and 15 are the same person twice: both kept, same prediction
    assert predictions.loc[14, "probability"] == predictions.loc[15, "probability"]
    assert "20 rows in, 20 rows predicted" in stdout, stdout


def test_saved_model_predicts_like_the_trained_one():
    trained = _trained_model()
    output = trained["tmp"] / "predictions_again.csv"
    assert _predict(NEW_PEOPLE, output, "--model", trained["model"])[0] == 0
    import joblib
    from src.config import load_config
    from src.predict import predict_new_data
    in_memory = predict_new_data(joblib.load(trained["model"]), pd.read_csv(NEW_PEOPLE),
                                 load_config(trained["config"]), 0.5, [0, 1])
    pd.testing.assert_series_equal(pd.read_csv(output)["probability"], in_memory["probability"],
                                   check_dtype=False, rtol=1e-6)


def test_missing_column_stops_with_a_clear_message():
    trained = _trained_model()
    broken = trained["tmp"] / "no_priors.csv"
    pd.read_csv(NEW_PEOPLE).drop(columns=["priors_count"]).to_csv(broken, index=False)
    output = trained["tmp"] / "should_not_exist.csv"
    code, _, stderr = _predict(broken, output, "--config", trained["config"])
    assert code == 1, "a missing column must stop the prediction"
    assert "lacks 1 column(s) the model needs: ['priors_count']" in stderr, stderr
    assert not output.exists(), "nothing is written when the prediction fails"


def test_other_library_version_is_refused_unless_allowed():
    trained = _trained_model()
    info_path = Path(metadata_path(trained["model"]))
    original = info_path.read_text(encoding="utf-8")
    try:
        info = json.loads(original)
        info["versions"]["scikit-learn"] = "0.0.1"
        info_path.write_text(json.dumps(info), encoding="utf-8")
        code, _, stderr = _predict(NEW_PEOPLE, trained["tmp"] / "v.csv", "--model", trained["model"])
        assert code == 1 and "scikit-learn 0.0.1 (saved)" in stderr, stderr
        code, stdout, _ = _predict(NEW_PEOPLE, trained["tmp"] / "v.csv", "--model", trained["model"],
                                   "--allow-version-mismatch")
        assert code == 0 and "version difference, scikit-learn" in stdout, stdout
    finally:
        info_path.write_text(original, encoding="utf-8")


def test_missing_model_stops_with_a_clear_message():
    trained = _trained_model()
    code, _, stderr = _predict(NEW_PEOPLE, trained["tmp"] / "x.csv", "--model", trained["tmp"] / "nope.joblib")
    assert code == 1 and "No saved model" in stderr and "python main.py" in stderr, stderr


def test_multiple_imputation_predicts_the_same_person_the_same_way():
    # sample_posterior=True would draw new values at every predict, so one person's probability would
    # depend on earlier calls and on the other rows: MultipleImputation predicts with the best guess.
    from src.config import load_config
    from src.data import load_data
    from src.model import build_pipeline
    from src.preprocessing import clean_dataset, split_features_target
    config = load_config("config.yaml")
    prep = {**config["preprocessing"],
            "imputation": {**config["preprocessing"]["imputation"], "numeric_strategy": "iterative", "n_imputations": 2}}
    df = clean_dataset(load_data(config["data"]["path"]), config["diagnostics"]).head(1500)
    X, y, _ = split_features_target(df, config["data"], prep["mnar_indicator_sources"])
    model = build_pipeline(prep, {"type": "logistic_regression", "params": {"max_iter": 500}}).fit(X, y)
    with_gaps = X[X["priors_count"].isna()].head(5)
    first = model.predict_proba(with_gaps)[:, 1]
    again = model.predict_proba(with_gaps)[:, 1]
    alone = [model.predict_proba(with_gaps.iloc[[i]])[0, 1] for i in range(len(with_gaps))]
    assert len(with_gaps) == 5 and (first == again).all() and (abs(first - alone) < 1e-12).all(), (first, again, alone)


def test_anomaly_score_drop_and_caps_still_predict_every_row():
    # week 11: the saved Pipeline holds the fitted detector (and the fit-only drop step), so predict.py
    # needs no change: still one prediction per input row
    tmp = Path(tempfile.mkdtemp(prefix="test_predict_w11_"))
    config = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    config["tuning"]["enabled"] = False
    config["anomaly"].update(method="lof", n_neighbors=20)
    config["outliers"].update(drop_share=0.05, drop_method="isolation_forest")
    config["preprocessing"].update(clip_quantiles=[0.01, 0.99], log1p_columns=["priors_count"])
    config["output"] = {"results_dir": str(tmp / "results"), "scoreboard": str(tmp / "results" / "runs.csv"),
                        "model_path": str(tmp / "model.joblib")}
    config_path = tmp / "config_w11.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        main.run(str(config_path))
    runs = pd.read_csv(tmp / "results" / "runs.csv")
    assert runs.loc[0, "anomaly"] == "lof(k=20); drop 5% (isolation_forest); clip 1%-99%; log1p 1 cols", runs.loc[0, "anomaly"]
    code, _, stderr = _predict(NEW_PEOPLE, tmp / "predictions.csv", "--model", tmp / "model.joblib")
    assert code == 0, stderr
    assert len(pd.read_csv(tmp / "predictions.csv")) == 20


TESTS = [
    test_model_and_information_file_are_saved,
    test_rows_out_equal_rows_in,
    test_saved_model_predicts_like_the_trained_one,
    test_missing_column_stops_with_a_clear_message,
    test_other_library_version_is_refused_unless_allowed,
    test_missing_model_stops_with_a_clear_message,
    test_multiple_imputation_predicts_the_same_person_the_same_way,
    test_anomaly_score_drop_and_caps_still_predict_every_row,
]

if __name__ == "__main__":
    failed = 0
    for test in TESTS:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception:                                  # noqa: BLE001 -- report every failure
            failed += 1
            print(f"FAIL  {test.__name__}")
            traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
