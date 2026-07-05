"""
Titanic Survival Workshop App — Flask Backend
Run: python app.py
Then open: http://localhost:5000
"""

import os, io, json, zipfile, warnings
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

warnings.filterwarnings("ignore")
app = Flask(__name__)

# ── Global model objects ──────────────────────────────────────────────────────
rf      = None
logreg  = None
scaler  = None
FEATURE_COLS = None
MODEL_STATS  = {}

STRUCT_DEFAULTS = {
    "Pclass": 3, "Sex": 0, "Age": 29.0,
    "SibSp": 0, "Parch": 0, "Fare": 14.45,
    "FamilySize": 1, "IsAlone": 1,
    "Embarked_Q": 0, "Embarked_S": 1,
    "Title_Miss": 0, "Title_Mr": 1, "Title_Mrs": 0, "Title_Rare": 0,
}

# ── Load or train model ───────────────────────────────────────────────────────
def try_load_bundle():
    """Try to load a previously saved titanic model bundle zip."""
    global rf, logreg, scaler, FEATURE_COLS
    import joblib

    bundle_path = "titanic_model_bundle.zip"
    if not os.path.exists(bundle_path):
        return False

    try:
        with zipfile.ZipFile(bundle_path, "r") as zf:
            zf.extractall(".")

        rf     = joblib.load("titanic_rf_model.joblib")
        logreg = joblib.load("titanic_logreg_model.joblib")
        scaler = joblib.load("titanic_scaler.joblib")

        meta_path = "titanic_model_metadata.json"
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            FEATURE_COLS = meta.get("feature_cols")

        print("✅ Loaded model from titanic_model_bundle.zip")
        return True
    except Exception as e:
        print(f"⚠️  Could not load bundle: {e}")
        return False


def train_fresh():
    """Download public Titanic dataset and train a fresh model."""
    global rf, logreg, scaler, FEATURE_COLS, MODEL_STATS

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (accuracy_score, precision_score,
                                  recall_score, f1_score, roc_auc_score)

    print("⬇️  Downloading Titanic dataset...")
    URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    train = pd.read_csv(URL)

    def preprocess(df, age_med=None, fare_med=None, emb_mode=None):
        df = df.copy()
        df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.")
        df["Title"] = df["Title"].apply(
            lambda t: t if t in ["Mr","Miss","Mrs","Master"] else "Rare"
        )
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        df["IsAlone"]    = (df["FamilySize"] == 1).astype(int)

        age_med  = age_med  or df["Age"].median()
        fare_med = fare_med or df["Fare"].median()
        emb_mode = emb_mode or df["Embarked"].mode()[0]

        df["Age"]      = df["Age"].fillna(age_med)
        df["Fare"]     = df["Fare"].fillna(fare_med)
        df["Embarked"] = df["Embarked"].fillna(emb_mode)
        df["Sex"]      = df["Sex"].map({"male": 0, "female": 1})
        df = pd.get_dummies(df, columns=["Embarked","Title"], drop_first=True)

        feat = ["Pclass","Sex","Age","SibSp","Parch","Fare",
                "FamilySize","IsAlone"] + \
               [c for c in df.columns
                if c.startswith("Embarked_") or c.startswith("Title_")]
        return df, feat, age_med, fare_med, emb_mode

    proc, feat, age_med, fare_med, emb_mode = preprocess(train)
    X = proc[feat]; y = proc["Survived"]
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)

    rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
    rf.fit(X_tr, y_tr)

    logreg = LogisticRegression(max_iter=1000)
    logreg.fit(X_tr_s, y_tr)

    FEATURE_COLS = feat

    rf_preds  = rf.predict(X_val)
    rf_probs  = rf.predict_proba(X_val)[:, 1]
    lr_preds  = logreg.predict(X_val_s)
    lr_probs  = logreg.predict_proba(X_val_s)[:, 1]

    MODEL_STATS = {
        "rf": {
            "accuracy":  round(accuracy_score(y_val, rf_preds), 4),
            "precision": round(precision_score(y_val, rf_preds), 4),
            "recall":    round(recall_score(y_val, rf_preds), 4),
            "f1":        round(f1_score(y_val, rf_preds), 4),
            "roc_auc":   round(roc_auc_score(y_val, rf_probs), 4),
        },
        "logreg": {
            "accuracy":  round(accuracy_score(y_val, lr_preds), 4),
            "precision": round(precision_score(y_val, lr_preds), 4),
            "recall":    round(recall_score(y_val, lr_preds), 4),
            "f1":        round(f1_score(y_val, lr_preds), 4),
            "roc_auc":   round(roc_auc_score(y_val, lr_probs), 4),
        },
        "feature_importances": dict(zip(
            feat,
            [round(v, 4) for v in rf.feature_importances_]
        )),
        "survival_rates": {
            "overall": round(y.mean(), 4),
            "female":  round(train[train["Sex"]=="female"]["Survived"].mean(), 4),
            "male":    round(train[train["Sex"]=="male"]["Survived"].mean(), 4),
            "class1":  round(train[train["Pclass"]==1]["Survived"].mean(), 4),
            "class2":  round(train[train["Pclass"]==2]["Survived"].mean(), 4),
            "class3":  round(train[train["Pclass"]==3]["Survived"].mean(), 4),
        }
    }
    print("✅ Fresh model trained.")


def build_input_row(data):
    """Convert frontend form data into a DataFrame row the model can consume."""
    row = {col: STRUCT_DEFAULTS.get(col, 0) for col in FEATURE_COLS}

    row["Pclass"]     = int(data.get("pclass", 3))
    row["Sex"]        = 1 if data.get("sex") == "female" else 0
    row["Age"]        = float(data.get("age", 29))
    row["SibSp"]      = int(data.get("sibsp", 0))
    row["Parch"]      = int(data.get("parch", 0))
    row["Fare"]       = float(data.get("fare", 14.45))

    fs = row["SibSp"] + row["Parch"] + 1
    row["FamilySize"] = fs
    row["IsAlone"]    = 1 if fs == 1 else 0

    embarked = data.get("embarked", "S")
    for e in ["Q", "S"]:
        key = f"Embarked_{e}"
        if key in row:
            row[key] = 1 if embarked == e else 0

    title = data.get("title", "Mr")
    for t in ["Miss", "Mr", "Mrs", "Rare"]:
        key = f"Title_{t}"
        if key in row:
            row[key] = 1 if title == t else 0

    return pd.DataFrame([row])[FEATURE_COLS]


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.json
    try:
        X = build_input_row(data)
        X_scaled = scaler.transform(X)

        rf_prob    = round(float(rf.predict_proba(X)[:, 1][0]), 4)
        lr_prob    = round(float(logreg.predict_proba(X_scaled)[:, 1][0]), 4)
        rf_pred    = int(rf.predict(X)[0])
        lr_pred    = int(logreg.predict(X_scaled)[0])

        # Feature contributions: importance × normalised value
        importances = rf.feature_importances_
        vals = X.values[0]
        contribs = {}
        for feat_name, imp, val in zip(FEATURE_COLS, importances, vals):
            contribs[feat_name] = round(float(imp * val), 5)

        return jsonify({
            "rf_prob":    rf_prob,
            "lr_prob":    lr_prob,
            "rf_pred":    rf_pred,
            "lr_pred":    lr_pred,
            "contribs":   contribs,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/model-stats")
def model_stats():
    return jsonify(MODEL_STATS)


# ── Boot ──────────────────────────────────────────────────────────────────────
# Load or train the model as soon as this module is imported.
# This runs whether started via `python app.py` (local dev) or via
# gunicorn (production, e.g. Render.com) so the model is always ready.
print("🚢 Titanic Workshop App starting...")
if not try_load_bundle():
    train_fresh()
print("✅ Model ready.")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"🌐 Open http://localhost:{port} in your browser")
    app.run(debug=False, host="0.0.0.0", port=port)
