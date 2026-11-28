"""
Predicts a file of new people with the model saved by `main.py`, without any training (week 10).

Run from the project folder (macOS, Linux and Windows):
    python main.py                                                   # train, evaluate, save models/model.joblib
    python predict.py data/compas_new_people.csv predictions.csv     # predict

    python predict.py data/adult_new.csv adult_predictions.csv --config config_adult.yaml

The output has one row per input row, in the input order (nothing is dropped, duplicates
included): the id (or the row number when the file has no id column), the probability of the
positive class (one `probability_<class>` column per class for three or more classes) and the
prediction, in the data's own labels.

The new file goes through exactly the cleaning used in training (`clean_dataset`, without
`drop_duplicate_rows`), with the settings saved next to the model (`models/model.json`), so a
later edit of the config file can't make training and prediction disagree. Every learned value
(medians, encodings, the model) comes from the saved pipeline: nothing is re-learned on new data.

Stops with a clear message, and exit code 1, when:
  - there is no saved model (run `python main.py` first);
  - the model was saved with another scikit-learn / XGBoost / category_encoders version
    (`--allow-version-mismatch` to try anyway);
  - the input file is missing, empty, or lacks a column the model needs.
"""
import argparse
import sys

from src.config import load_config
from src.data import load_data
from src.predict import load_model, predict_new_data, save_predictions


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Predict a file of new rows with the model saved by main.py.")
    parser.add_argument("input", help="file with the same columns as the training data (no target needed)")
    parser.add_argument("output", nargs="?", default="predictions.csv", help="where to write the predictions")
    parser.add_argument("--config", default="config.yaml",
                        help="config file whose output.model_path names the model (default: config.yaml)")
    parser.add_argument("--model", help="path of a saved model (overrides the config's output.model_path)")
    parser.add_argument("--threshold", type=float,
                        help="yes/no target: predict the positive class at this probability or above "
                             "(default: predict.threshold in the training config, else 0.5)")
    parser.add_argument("--allow-version-mismatch", action="store_true",
                        help="load the model even if it was saved with other library versions")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        model_path = args.model or load_config(args.config)["output"]["model_path"]
        model, info, warnings = load_model(model_path, allow_version_mismatch=args.allow_version_mismatch)
        for warning in warnings:
            print(f"Note: version difference, {warning}")
        config = info["config"]                          # the settings the model was trained with
        predict_section = config.get("predict") or {}
        threshold = args.threshold if args.threshold is not None else predict_section.get("threshold", 0.5)
        if not 0 < threshold < 1:
            raise ValueError(f"--threshold must be between 0 and 1, got {threshold}")
        read_options = predict_section.get("read_options") or config["data"].get("read_options") or {}
        new_data = load_data(args.input, **read_options)
        predictions = predict_new_data(model, new_data, config, threshold, info["classes"])
        save_predictions(predictions, args.output)
    except (FileNotFoundError, ValueError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Model: {model_path} (run {info['run']}, trained on {info['data']})")
    print(f"{len(new_data)} rows in, {len(predictions)} rows predicted -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
