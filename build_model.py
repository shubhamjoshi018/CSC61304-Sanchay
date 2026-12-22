"""Build the saved model files from the dataset, using the settings chosen in the notebook.

The staff app calls this by itself when the models folder is missing, or when the saved
files came from another scikit-learn version. It can also be run directly:  python build_model.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from bank_features import DomainFeatures, IQRClipper

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
SEED = 42
# Results of the search in notebook section 6 (Google Colab run)
CALL_FROM, LATER_BELOW = .78, .46
THRESHOLDS = {"Logistic regression": .644, "Gradient boosting": .647}
SETTINGS = {
    "Logistic regression": (LogisticRegression(C=1, max_iter=3000, class_weight="balanced"), 75),
    "Gradient boosting": (HistGradientBoostingClassifier(
        learning_rate=.12, max_iter=100, max_leaf_nodes=31, min_samples_leaf=50, max_features=.5,
        l2_regularization=0, class_weight="balanced", random_state=SEED), 50),
}
EDU_ORDER = ["illiterate", "basic.4y", "basic.6y", "basic.9y", "high.school", "professional.course", "university.degree"]
CLIPPED = ["age", "contact_fatigue"]
NUMERIC = ["previous", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
NOMINAL = ["job", "marital", "default", "housing", "loan", "contact", "month", "day_of_week", "poutcome", "life_stage"]
FLAGS = ["prev_contacted", "loan_burden"]


def find_data():
    """Look for the dataset in the data folder, next to this file, and in Colab."""
    name = "bank-additional-full.csv"
    return next((p for p in (ROOT / "data" / name, ROOT / name, Path("/content") / name) if p.exists()), None)


def make_pipeline(model, percentile):
    """Same steps as notebook section 4: features, preprocessing, selection, classifier."""
    number = lambda *extra: Pipeline([("impute", SimpleImputer(strategy="median")), *extra, ("scale", StandardScaler())])
    prep = ColumnTransformer([
        ("clip", number(("iqr", IQRClipper(k=1.5))), CLIPPED),
        ("num", number(), NUMERIC),
        ("edu", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("ordinal", OrdinalEncoder(categories=[EDU_ORDER])),
                          ("scale", StandardScaler())]), ["education"]),
        ("nom", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), NOMINAL),
        ("flag", "passthrough", FLAGS),
    ], verbose_feature_names_out=False)
    return Pipeline([("domain", DomainFeatures()), ("prep", prep),
                     ("select", SelectPercentile(f_classif, percentile=percentile)), ("model", model)])


def build(csv_path):
    data = pd.read_csv(csv_path, sep=";").drop_duplicates().reset_index(drop=True)
    y, X = (data["y"] == "yes").astype(int), data.drop(columns="y")
    for col in ["job", "marital", "education", "housing", "loan"]:
        X[col] = X[col].astype(object).where(X[col] != "unknown", np.nan)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.20, stratify=y, random_state=SEED)
    MODELS.mkdir(exist_ok=True)

    results = {}
    for name, (estimator, percentile) in SETTINGS.items():
        pipe = make_pipeline(estimator, percentile).fit(X_train, y_train)
        p, cut = pipe.predict_proba(X_test)[:, 1], THRESHOLDS[name]
        pred = (p >= cut).astype(int)
        results[f"{name} | {cut:.2f} (tuned)"] = {
            "accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred), "ROC-AUC": roc_auc_score(y_test, p), "PR-AUC": average_precision_score(y_test, p)}
        bundle = {"pipeline": pipe, "threshold": cut, "sklearn": sklearn.__version__}
        if name == "Gradient boosting":
            rates = X_train["euribor3m"]
            bundle |= {"call_from": CALL_FROM, "later_below": LATER_BELOW, "columns": list(X_train.columns),
                       "levels": {c: sorted(X_train[c].dropna().unique()) for c in X_train.select_dtypes(exclude="number")},
                       "rate_range": (float(rates.min()), float(rates.max()))}
        joblib.dump(bundle, MODELS / f"sanchay_{name.lower().replace(' ', '_')}.pkl")

    # training shares for the drift monitor
    reference = {c: X_train[c].fillna("unknown").value_counts(normalize=True).round(4).to_dict()
                 for c in ["job", "education", "contact", "poutcome", "month"]}
    edges = {"euribor3m": [1, 2, 3, 4, 4.9], "nr.employed": [5000, 5050, 5100, 5150, 5200]}
    for c, cuts in edges.items():
        shares = pd.Series(np.digitize(X_train[c], cuts)).value_counts(normalize=True)
        reference[c] = {str(k): round(float(v), 4) for k, v in shares.items()}
    (MODELS / "monitor_reference.json").write_text(json.dumps(reference | {"_edges": edges}))
    sample = X_test.head(200).astype(object)
    rows = sample.where(sample.notna(), None).to_dict("records")
    (MODELS / "parity_sample.json").write_text(json.dumps({"rows": rows}, default=float))
    saved = MODELS / "metrics.json"
    metrics = json.loads(saved.read_text()) if saved.exists() else {}
    metrics["results"] = {k: {m: round(float(v), 4) for m, v in r.items()} for k, r in results.items()}
    saved.write_text(json.dumps(metrics, indent=1))
    return metrics["results"]


if __name__ == "__main__":
    path = find_data()
    if path is None:
        raise SystemExit("Put bank-additional-full.csv in the data folder first.")
    print("scikit-learn", sklearn.__version__)
    print(pd.DataFrame(build(path)).T)
