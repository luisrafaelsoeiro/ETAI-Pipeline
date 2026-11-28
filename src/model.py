"""Model construction: the model alone (`build_model`), the feature selector (`VoteSelector`),
preprocessing + selection + model (`build_pipeline`) and, optionally, several of those pipelines
on several completed datasets (`MultipleImputation`, week 10)."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (makes IterativeImputer importable)
from sklearn.impute import IterativeImputer
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocessing import AnomalyScore, build_preprocessor, drop_most_anomalous


def adaboost(max_depth: int = 1, **params):
    """
    AdaBoost over decision trees of depth `max_depth` (1 = stumps); `params` go to
    AdaBoostClassifier. The trees' depth is tuned as `model__estimator__max_depth`.
    """
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


def oblique_random_forest(n_estimators: int = 100, n_components: int = 10, density="auto",
                          random_state=None, n_jobs=None, **tree_params):
    """
    A forest of oblique trees: each tree is fit on a bootstrap sample, on `n_components`
    random sparse linear combinations of the features (a new set per tree), so its splits are
    hyperplanes. `tree_params` go to every tree (`max_features` defaults to "sqrt"). Tuned as
    `model__estimator__tree__<param>` and `model__estimator__project__<param>`.
    """
    tree_params.setdefault("max_features", "sqrt")
    oblique_tree = Pipeline([
        ("project", SparseRandomProjection(n_components=n_components, density=density)),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])
    return BaggingClassifier(estimator=oblique_tree, n_estimators=n_estimators,
                             random_state=random_state, n_jobs=n_jobs)


_MODELS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": oblique_random_forest,
    "adaboost": adaboost,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "naive_bayes": GaussianNB,
    "xgboost": XGBClassifier,
}


def build_model(model_config: dict):
    """Builds the model named by `model_config["type"]` with `model_config["params"]`."""
    model_type = model_config["type"]
    params = model_config.get("params") or {}

    if model_type not in _MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(_MODELS)}")

    return _MODELS[model_type](**params)


class VoteSelector(SelectorMixin, BaseEstimator):
    """
    Keeps the features chosen by at least `min_votes` of three models, fitted on the training
    rows only: a random forest and gradient boosting vote for features with above-average
    importance, an L1-penalised logistic regression for features it doesn't shrink to zero.

    Week 9, for any dataset: with three or more classes the L1 model has one row of
    coefficients per class, and a feature counts as used when it is non-zero for ANY class
    (with two classes that is the single row, as before). If no feature reaches `min_votes`,
    the most-voted features are kept, so the model never receives zero columns.
    """

    def __init__(self, min_votes: int = 2, random_state=None):
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
        booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
        lasso = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear")
        if len(np.unique(y)) > 2:
            # liblinear fits two classes only: one L1 model per class (one vs rest), one row of
            # coefficients each
            lasso = OneVsRestClassifier(lasso).fit(X, y)
            coefficients = np.vstack([estimator.coef_ for estimator in lasso.estimators_])
        else:
            coefficients = lasso.fit(X, y).coef_
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean())
                       + (np.abs(coefficients).max(axis=0) > 1e-8))
        self.support_ = self.votes_ >= self.min_votes
        if not self.support_.any():
            self.support_ = self.votes_ == self.votes_.max()
        return self

    def _get_support_mask(self):
        return self.support_



class MultipleImputation(ClassifierMixin, BaseEstimator):
    """
    Week 10, challenge B1: MICE as the theory describes it. Fits `n_imputations` copies of
    `pipeline`, each with `IterativeImputer(sample_posterior=True, random_state=random_state + i)`
    as its numeric imputer: every gap is drawn at random around the regression's guess, so each
    copy trains on a different completed dataset. The prediction averages their probabilities.

    The random draws are for TRAINING only. Once a copy is fitted, its imputer fills the gaps of the
    rows it predicts with its best guess (`sample_posterior` switched off): scikit-learn would
    otherwise draw again at every `transform`, from a generator that moves on with every call, so
    the same person would get a different probability depending on how often the model had been
    used and on the other rows in the file. The copies still differ (each imputer was fitted on its
    own draws), and their probabilities are averaged.

    It behaves like any classifier (cross-validation, scorers, `predict_proba`, saving), at
    `n_imputations` times the cost of one pipeline. Hyperparameters of the inner pipeline are
    addressed with a `pipeline__` prefix (`pipeline__model__max_depth`).
    """

    def __init__(self, pipeline=None, n_imputations: int = 5, max_iter: int = 10, random_state=None):
        self.pipeline = pipeline
        self.n_imputations = n_imputations
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        self.pipelines_ = []
        for i in range(self.n_imputations):
            seed = None if self.random_state is None else self.random_state + i
            copy = clone(self.pipeline).set_params(
                prep__numeric__impute=IterativeImputer(sample_posterior=True, max_iter=self.max_iter,
                                                       random_state=seed))
            copy.fit(X, y)                                   # trained on its own random draws
            # predicts with the best guess: set on the FITTED imputer (the ColumnTransformer
            # predicts with its fitted copies, `transformers_`, which set_params doesn't reach)
            copy["prep"].named_transformers_["numeric"]["impute"].sample_posterior = False
            self.pipelines_.append(copy)
        self.classes_ = self.pipelines_[0].classes_
        return self

    def predict_proba(self, X):
        return np.mean([pipeline.predict_proba(X) for pipeline in self.pipelines_], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def fitted_pipeline(model):
    """The (first) fitted Pipeline inside `model`: the model itself, or the first of the
    `MultipleImputation` copies (they share every step but the imputer's random draws)."""
    return model.pipelines_[0] if isinstance(model, MultipleImputation) else model


def without_cache(model):
    """Removes the cache folder from a fitted model before it is saved (the folder is deleted at
    the end of the run, and a saved model doesn't need it)."""
    for pipeline in (model.pipelines_ if isinstance(model, MultipleImputation) else [model]):
        pipeline.set_params(memory=None)
    if isinstance(model, MultipleImputation):
        model.pipeline.set_params(memory=None)
    return model


def build_pipeline(preprocessing_config: dict, model_config: dict, selection_config: dict = None,
                   memory=None, anomaly_config: dict = None, outliers_config: dict = None) -> Pipeline:
    """
    The estimator that is cross-validated, tuned and refit: preprocessing, the anomaly score
    (if `anomaly_config["method"]` is not "none"), feature selection (if
    `selection_config["enabled"]`) and model as one Pipeline, so every learned step is re-fit
    on the training part of each fold. Step names address hyperparameters from outside
    (`model__max_depth`, `select__min_votes`, `anomaly__n_neighbors`). `memory` (a folder)
    caches the fitted preprocessing, anomaly and selection steps: a fit on the same rows with
    the same settings is reused instead of repeated, so tuning the model doesn't refit them in
    every trial.

    Week 11 challenge: with `outliers_config["drop_share"]` > 0, a "drop" step right after the anomaly
    score removes that share of the most anomalous TRAINING rows of each fold (imbalanced-learn's
    FunctionSampler, so the Pipeline is imbalanced-learn's: a sampler only acts during fit, never on
    validation rows or new people).

    Week 10: with `imputation.n_imputations` > 1 the Pipeline is wrapped in `MultipleImputation`
    (that many copies, each on its own completed dataset; parameters get a `pipeline__` prefix).
    """
    steps = [("prep", build_preprocessor(preprocessing_config))]
    if anomaly_config and anomaly_config.get("method", "none") != "none":
        steps.append(("anomaly", AnomalyScore(method=anomaly_config["method"],
                                              n_neighbors=anomaly_config.get("n_neighbors", 20),
                                              random_state=anomaly_config.get("random_state"))))
    pipeline_class = Pipeline
    if outliers_config and (outliers_config.get("drop_share") or 0) > 0:
        from imblearn import FunctionSampler                      # only needed for this option
        from imblearn.pipeline import Pipeline as SamplerPipeline
        steps.append(("drop", FunctionSampler(
            func=drop_most_anomalous,
            kw_args={"method": outliers_config.get("drop_method", "isolation_forest"),
                     "share": outliers_config["drop_share"],
                     "n_neighbors": outliers_config.get("n_neighbors", 20),
                     "random_state": outliers_config.get("random_state")})))
        pipeline_class = SamplerPipeline
    if selection_config and selection_config.get("enabled", False):
        steps.append(("select", VoteSelector(min_votes=selection_config.get("min_votes", 2),
                                             random_state=selection_config.get("random_state"))))
    steps.append(("model", build_model(model_config)))
    pipeline = pipeline_class(steps, memory=memory)

    imputation = preprocessing_config.get("imputation") or {}
    if (imputation.get("n_imputations") or 1) > 1:
        return MultipleImputation(pipeline, n_imputations=imputation["n_imputations"],
                                  max_iter=imputation.get("max_iter", 10),
                                  random_state=preprocessing_config.get("random_state"))
    return pipeline
