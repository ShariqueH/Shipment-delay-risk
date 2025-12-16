import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from load_data import load_data
from features import build_features

def main():
    df = load_data()
    df = build_features(df)

    target = "is_late"
    X = df.drop(columns=[target])
    y = df[target].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ]), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_cols),
        ]
    )

    model = Pipeline(steps=[
        ("preprocess", pre),
        ("clf", LogisticRegression(max_iter=300))
    ])

    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "late_rate": float(y.mean()),
    }

    # Save artifacts
    joblib.dump(model, "reports/model.joblib")
    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete ✅")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
