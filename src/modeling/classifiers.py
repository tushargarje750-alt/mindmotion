"""The model zoo: every classifier we compare, plus its hyperparameter grid.

Each model is an sklearn ``Pipeline``. A pipeline chains preprocessing and
the classifier into ONE object, so ``fit`` learns the scaling from the
training data only and ``predict`` re-uses it. That prevents a subtle
form of data leakage (learning the scaling from test data).

The classifiers and the idea behind each
----------------------------------------
* **dummy** - always predicts the most frequent class. Not a real model:
  the *baseline* every other result must beat. If a model barely beats
  it, the model has learned almost nothing.
* **knn** (k-nearest neighbours) - labels a window like the k most similar
  training windows. No training at all, but sensitive to feature scaling
  and to many irrelevant features.
* **svm_rbf** (support vector machine, RBF kernel) - finds a boundary with
  the widest possible margin between classes, bent by the kernel to
  separate classes that are not linearly separable. ``C`` trades margin
  width against training errors; ``gamma`` controls how curvy the boundary is.
* **logreg** (logistic regression) - a linear model that outputs class
  probabilities. Simple, fast, and a good "is a straight boundary enough?" test.
* **random_forest** - many decision trees, each trained on a random part of
  the data and features; their votes are averaged. Robust and gives
  feature importances (used in Phase 6).
* **naive_bayes** (Gaussian) - assumes every feature is independent and
  normally distributed within each class. Usually not true, but very fast;
  a classic baseline.
* **hist_gb** (histogram gradient boosting) - trees built one after another,
  each correcting the previous ones' mistakes. Often the strongest
  classical model on tabular features.
* **mlp** (multi-layer perceptron) - a small neural network with one hidden
  layer.

Why some models get a StandardScaler and trees do not
-----------------------------------------------------
KNN, SVM, logistic regression and MLP compare features by distances or
weighted sums, so a feature measured in degrees (head yaw: tens) would
drown out one measured in screen fractions (0..1). ``StandardScaler``
rescales every feature to mean 0, standard deviation 1. Decision trees
only ask "is feature X above threshold t?", and the answer does not change
when a feature is rescaled, so trees need no scaler.
"""

from __future__ import annotations

from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ALL_MODELS = [
    "dummy", "knn", "svm_rbf", "logreg", "random_forest", "naive_bayes", "hist_gb", "mlp",
]
TREE_MODELS = {"random_forest", "hist_gb"}   # no scaler needed (see module docstring)
BASELINE_MODEL = "dummy"


def make_estimator(name: str, random_state: int, fixed: dict[str, Any]) -> Any:
    """The bare classifier for a model name, with sensible fixed settings."""
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if name == "knn":
        return KNeighborsClassifier()
    if name == "svm_rbf":
        return SVC(kernel="rbf", random_state=random_state)
    if name == "logreg":
        return LogisticRegression(max_iter=fixed["logreg_max_iter"], random_state=random_state)
    if name == "random_forest":
        return RandomForestClassifier(random_state=random_state, n_jobs=1)
    if name == "naive_bayes":
        return GaussianNB()
    if name == "hist_gb":
        return HistGradientBoostingClassifier(
            max_iter=fixed["hist_gb_max_iter"], max_bins=fixed["hist_gb_max_bins"],
            max_features=fixed["hist_gb_max_features"], early_stopping=True,
            random_state=random_state,
        )
    if name == "mlp":
        return MLPClassifier(
            max_iter=fixed["mlp_max_iter"], early_stopping=True, random_state=random_state
        )
    raise ValueError(f"Unknown model name: {name}. Choose from {ALL_MODELS}.")


def build_model(name: str, random_state: int, fixed: dict[str, Any]) -> Pipeline:
    """A ready-to-train pipeline: [StandardScaler ->] classifier."""
    steps = []
    if name not in TREE_MODELS:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", make_estimator(name, random_state, fixed)))
    return Pipeline(steps)


def with_probabilities(pipeline: Pipeline) -> Pipeline:
    """Make sure the final model can output class probabilities (for the live demo).

    Every model except the SVM has ``predict_proba`` built in. An SVM only
    outputs distances to its boundary; ``CalibratedClassifierCV`` learns how
    to turn those distances into probabilities (it is what scikit-learn
    recommends instead of the old ``SVC(probability=True)``).
    """
    classifier = pipeline.named_steps["clf"]
    if hasattr(classifier, "predict_proba"):
        return pipeline
    steps = pipeline.steps[:-1] + [("clf", CalibratedClassifierCV(classifier, ensemble=False))]
    return Pipeline(steps)


def param_grid(name: str, grids: dict[str, dict[str, list]]) -> dict[str, list]:
    """The grid for GridSearchCV, with names prefixed by the pipeline step (``clf__C``).

    YAML lists like ``[64]`` for layer sizes are turned into tuples,
    which is what MLPClassifier expects.
    """
    grid = {}
    for parameter, values in (grids.get(name) or {}).items():
        if parameter == "hidden_layer_sizes":
            values = [tuple(value) for value in values]
        grid[f"clf__{parameter}"] = list(values)
    return grid


def quick_params(grid: dict[str, list]) -> dict[str, Any]:
    """First value of every grid entry: used by ``--quick`` to skip tuning."""
    return {parameter: values[0] for parameter, values in grid.items()}
