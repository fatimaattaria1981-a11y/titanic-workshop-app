"""
Titanic Survival Workshop App — Flask Backend
Run: python app.py
Then open: http://localhost:5000
"""

import os, io, json, zipfile, warnings
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, Response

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
if __name__ == "__main__":
    print("🚢 Titanic Workshop App starting...")
    if not try_load_bundle():
        train_fresh()
    print(f"🌐 Open http://localhost:5000 in your browser")
    app.run(debug=True, port=5000)


# ── Embedded Frontend (full HTML/CSS/JS) ──────────────────────────────────────
FRONTEND_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Titanic Survival Predictor · Workshop</title>
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
/* ── Tokens ─────────────────────────────────────────────── */
:root {
  --navy:      #08111E;
  --navy-mid:  #0F1F33;
  --navy-card: #152840;
  --navy-lite: #1E3A57;
  --gold:      #C9A84C;
  --gold-lite: #E2C47A;
  --cream:     #F0EBE0;
  --cream-dim: #B8B0A0;
  --teal:      #3FC6BB;
  --red:       #E05A52;
  --blue-mid:  #4A90C4;
  --font-display: 'Playfair Display', serif;
  --font-body:    'Inter', sans-serif;
  --font-mono:    'JetBrains Mono', monospace;
  --radius:    12px;
  --radius-sm: 6px;
}

/* ── Reset & Base ───────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

body {
  background: var(--navy);
  color: var(--cream);
  font-family: var(--font-body);
  font-size: 14px;
  min-height: 100vh;
  overflow-x: hidden;
}

/* ── Header ─────────────────────────────────────────────── */
header {
  background: linear-gradient(180deg, #030B14 0%, var(--navy-mid) 100%);
  border-bottom: 1px solid rgba(201,168,76,0.25);
  padding: 0 32px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 70px;
  position: sticky;
  top: 0;
  z-index: 100;
}

.header-brand {
  display: flex;
  align-items: center;
  gap: 14px;
}

.header-brand .ship-icon {
  font-size: 26px;
  line-height: 1;
}

.header-brand h1 {
  font-family: var(--font-display);
  font-size: 20px;
  font-weight: 700;
  color: var(--gold);
  letter-spacing: 0.5px;
}

.header-brand p {
  font-size: 11px;
  color: var(--cream-dim);
  letter-spacing: 1.5px;
  text-transform: uppercase;
}

.header-badge {
  background: rgba(201,168,76,0.12);
  border: 1px solid rgba(201,168,76,0.3);
  color: var(--gold);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 1px;
  text-transform: uppercase;
  padding: 5px 14px;
  border-radius: 20px;
}

/* ── Hero Strip ─────────────────────────────────────────── */
.hero {
  background: linear-gradient(135deg, var(--navy-mid) 0%, #0A1A2E 50%, #0D2035 100%);
  border-bottom: 1px solid rgba(201,168,76,0.15);
  padding: 28px 32px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 20px;
}

.hero-left h2 {
  font-family: var(--font-display);
  font-size: 28px;
  font-weight: 900;
  color: var(--cream);
  line-height: 1.2;
}

.hero-left h2 em {
  font-style: normal;
  color: var(--gold);
}

.hero-left p {
  color: var(--cream-dim);
  font-size: 13px;
  margin-top: 6px;
  max-width: 480px;
  line-height: 1.6;
}

.hero-stats {
  display: flex;
  gap: 24px;
  flex-shrink: 0;
}

.hero-stat {
  text-align: center;
  border-left: 1px solid rgba(201,168,76,0.2);
  padding-left: 24px;
}

.hero-stat .val {
  font-family: var(--font-display);
  font-size: 28px;
  font-weight: 700;
  color: var(--gold);
}

.hero-stat .lbl {
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 1.2px;
  color: var(--cream-dim);
  margin-top: 2px;
}

/* ── Main Layout ─────────────────────────────────────────── */
main {
  display: grid;
  grid-template-columns: 340px 1fr;
  gap: 0;
  min-height: calc(100vh - 180px);
}

/* ── Left Panel — Controls ───────────────────────────────── */
.panel-controls {
  background: var(--navy-mid);
  border-right: 1px solid rgba(255,255,255,0.06);
  padding: 24px 22px;
  overflow-y: auto;
}

.panel-controls h3 {
  font-family: var(--font-display);
  font-size: 15px;
  color: var(--gold);
  margin-bottom: 20px;
  letter-spacing: 0.3px;
  display: flex;
  align-items: center;
  gap: 8px;
}

.panel-controls h3::after {
  content: '';
  flex: 1;
  height: 1px;
  background: rgba(201,168,76,0.2);
}

.form-group {
  margin-bottom: 18px;
}

.form-group label {
  display: flex;
  justify-content: space-between;
  font-size: 11px;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 1px;
  color: var(--cream-dim);
  margin-bottom: 8px;
}

.form-group label span {
  font-family: var(--font-mono);
  font-size: 12px;
  color: var(--gold);
  text-transform: none;
  letter-spacing: 0;
}

input[type=range] {
  -webkit-appearance: none;
  width: 100%;
  height: 4px;
  border-radius: 2px;
  background: var(--navy-lite);
  outline: none;
}

input[type=range]::-webkit-slider-thumb {
  -webkit-appearance: none;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: var(--gold);
  cursor: pointer;
  border: 2px solid var(--navy-mid);
  box-shadow: 0 0 0 3px rgba(201,168,76,0.2);
}

.select-group {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}

.btn-select {
  background: var(--navy-card);
  border: 1px solid rgba(255,255,255,0.08);
  color: var(--cream-dim);
  padding: 8px;
  border-radius: var(--radius-sm);
  cursor: pointer;
  font-size: 12px;
  font-family: var(--font-body);
  transition: all 0.15s;
  text-align: center;
}

.btn-select:hover {
  border-color: var(--gold);
  color: var(--cream);
}

.btn-select.active {
  background: rgba(201,168,76,0.15);
  border-color: var(--gold);
  color: var(--gold);
  font-weight: 600;
}

.btn-select.active-teal {
  background: rgba(63,198,187,0.15);
  border-color: var(--teal);
  color: var(--teal);
  font-weight: 600;
}

.btn-predict {
  width: 100%;
  background: var(--gold);
  color: var(--navy);
  border: none;
  padding: 13px;
  border-radius: var(--radius);
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.5px;
  cursor: pointer;
  margin-top: 8px;
  transition: all 0.2s;
  text-transform: uppercase;
}

.btn-predict:hover {
  background: var(--gold-lite);
  transform: translateY(-1px);
  box-shadow: 0 6px 20px rgba(201,168,76,0.3);
}

.btn-predict:active { transform: translateY(0); }

.divider {
  height: 1px;
  background: rgba(255,255,255,0.06);
  margin: 20px 0;
}

/* ── Right Panel — Visualisations ───────────────────────── */
.panel-viz {
  padding: 24px 28px;
  display: flex;
  flex-direction: column;
  gap: 20px;
  overflow-y: auto;
}

/* ── Porthole Gauge ──────────────────────────────────────── */
.porthole-section {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 20px;
}

.porthole-card {
  background: var(--navy-card);
  border: 1px solid rgba(255,255,255,0.07);
  border-radius: var(--radius);
  padding: 20px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
}

.porthole-card h4 {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 1.2px;
  color: var(--cream-dim);
  font-weight: 500;
}

.porthole-wrap {
  position: relative;
  width: 160px;
  height: 160px;
}

.porthole-svg {
  width: 100%;
  height: 100%;
}

.porthole-label {
  position: absolute;
  top: 50%;
  left: 50%;
  transform: translate(-50%,-50%);
  text-align: center;
}

.porthole-pct {
  font-family: var(--font-display);
  font-size: 32px;
  font-weight: 700;
  line-height: 1;
}

.porthole-verdict {
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 1px;
  margin-top: 4px;
  font-weight: 600;
}

/* ── Cards row ───────────────────────────────────────────── */
.cards-row {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px;
}

.stat-card {
  background: var(--navy-card);
  border: 1px solid rgba(255,255,255,0.07);
  border-radius: var(--radius);
  padding: 16px;
  text-align: center;
}

.stat-card .val {
  font-family: var(--font-mono);
  font-size: 22px;
  font-weight: 500;
}

.stat-card .key {
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 1px;
  color: var(--cream-dim);
  margin-top: 4px;
}

/* ── Charts ─────────────────────────────────────────────── */
.charts-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 20px;
}

.chart-card {
  background: var(--navy-card);
  border: 1px solid rgba(255,255,255,0.07);
  border-radius: var(--radius);
  padding: 20px;
}

.chart-card h4 {
  font-family: var(--font-display);
  font-size: 14px;
  color: var(--cream);
  margin-bottom: 16px;
  font-weight: 600;
}

.chart-card .sub {
  font-size: 11px;
  color: var(--cream-dim);
  margin-top: -10px;
  margin-bottom: 14px;
}

.chart-wrap {
  height: 220px;
  position: relative;
}

/* ── Historical rates ─────────────────────────────────────── */
.hist-grid {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 10px;
  margin-top: 6px;
}

.hist-item {
  text-align: center;
}

.hist-bar-wrap {
  height: 60px;
  display: flex;
  align-items: flex-end;
  justify-content: center;
  margin-bottom: 6px;
}

.hist-bar {
  width: 28px;
  border-radius: 4px 4px 0 0;
  transition: height 0.6s ease;
  position: relative;
}

.hist-bar.survived { background: var(--teal); }
.hist-bar.died     { background: var(--red); }

.hist-pct {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 500;
}

.hist-lbl {
  font-size: 9px;
  text-transform: uppercase;
  letter-spacing: 0.8px;
  color: var(--cream-dim);
  margin-top: 2px;
}

/* ── Model performance table ─────────────────────────────── */
.perf-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
}

.perf-table th {
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 1px;
  color: var(--cream-dim);
  padding: 6px 10px;
  text-align: left;
  border-bottom: 1px solid rgba(255,255,255,0.06);
  font-weight: 500;
}

.perf-table td {
  padding: 9px 10px;
  border-bottom: 1px solid rgba(255,255,255,0.04);
  font-family: var(--font-mono);
  font-size: 12px;
}

.perf-table tr:last-child td { border: none; }

.perf-bar {
  height: 5px;
  border-radius: 3px;
  margin-top: 3px;
  transition: width 0.5s ease;
}

/* ── Loading state ────────────────────────────────────────── */
.loading-overlay {
  position: fixed;
  inset: 0;
  background: var(--navy);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  z-index: 999;
  gap: 20px;
  transition: opacity 0.5s;
}

.loading-overlay.hidden {
  opacity: 0;
  pointer-events: none;
}

.loader-ship {
  font-size: 48px;
  animation: sway 2s ease-in-out infinite;
}

@keyframes sway {
  0%,100% { transform: rotate(-5deg) translateY(0); }
  50%      { transform: rotate(5deg) translateY(-8px); }
}

.loader-text {
  font-family: var(--font-display);
  font-size: 20px;
  color: var(--gold);
}

.loader-sub {
  font-size: 12px;
  color: var(--cream-dim);
  letter-spacing: 1px;
}

/* ── Highlight on new prediction ──────────────────────────── */
@keyframes pulse-gold {
  0%   { box-shadow: 0 0 0 0 rgba(201,168,76,0.5); }
  70%  { box-shadow: 0 0 0 12px rgba(201,168,76,0); }
  100% { box-shadow: 0 0 0 0 rgba(201,168,76,0); }
}

.pulse { animation: pulse-gold 0.6s ease-out; }

/* ── Tooltip ──────────────────────────────────────────────── */
.tooltip {
  position: relative;
  cursor: help;
}

.tooltip::after {
  content: attr(data-tip);
  position: absolute;
  bottom: calc(100% + 6px);
  left: 50%;
  transform: translateX(-50%);
  background: var(--navy-lite);
  border: 1px solid rgba(201,168,76,0.3);
  color: var(--cream);
  font-size: 11px;
  padding: 5px 10px;
  border-radius: 4px;
  white-space: nowrap;
  pointer-events: none;
  opacity: 0;
  transition: opacity 0.2s;
  z-index: 10;
}

.tooltip:hover::after { opacity: 1; }
</style>
</head>
<body>

<!-- Loading overlay -->
<div class="loading-overlay" id="loadingOverlay">
  <div class="loader-ship">🚢</div>
  <div class="loader-text">Loading the Workshop</div>
  <div class="loader-sub">Training model & fetching data...</div>
</div>

<!-- Header -->
<header>
  <div class="header-brand">
    <span class="ship-icon">🚢</span>
    <div>
      <h1>Titanic Survival Predictor</h1>
      <p>Machine Learning Workshop · Interactive Demo</p>
    </div>
  </div>
  <span class="header-badge">Workshop Mode</span>
</header>

<!-- Hero -->
<div class="hero">
  <div class="hero-left">
    <h2>What did the model <em>actually learn?</em></h2>
    <p>
      Adjust the passenger's profile on the left and watch the predictions update in real time.
      Two models — Random Forest &amp; Logistic Regression — vote on survival probability.
    </p>
  </div>
  <div class="hero-stats" id="heroStats">
    <div class="hero-stat">
      <div class="val" id="statOverall">—</div>
      <div class="lbl">Overall Survival</div>
    </div>
    <div class="hero-stat">
      <div class="val" id="statFemale">—</div>
      <div class="lbl">Female Survival</div>
    </div>
    <div class="hero-stat">
      <div class="val" id="statMale">—</div>
      <div class="lbl">Male Survival</div>
    </div>
  </div>
</div>

<!-- Main -->
<main>

  <!-- LEFT: Controls -->
  <aside class="panel-controls">
    <h3>Passenger Profile</h3>

    <div class="form-group">
      <label>Sex <span id="valSex">Male</span></label>
      <div class="select-group">
        <button class="btn-select active" id="btnMale" onclick="setSex('male')">♂ Male</button>
        <button class="btn-select" id="btnFemale" onclick="setSex('female')">♀ Female</button>
      </div>
    </div>

    <div class="form-group">
      <label>Passenger Class <span id="valPclass">3rd</span></label>
      <div class="select-group" style="grid-template-columns:1fr 1fr 1fr">
        <button class="btn-select" id="btnP1" onclick="setPclass(1)">1st</button>
        <button class="btn-select" id="btnP2" onclick="setPclass(2)">2nd</button>
        <button class="btn-select active" id="btnP3" onclick="setPclass(3)">3rd</button>
      </div>
    </div>

    <div class="form-group">
      <label>Age <span id="valAge">29</span></label>
      <input type="range" id="slAge" min="1" max="80" value="29"
             oninput="document.getElementById('valAge').textContent=this.value; debouncedPredict()">
    </div>

    <div class="form-group">
      <label>Fare (£) <span id="valFare">14.45</span></label>
      <input type="range" id="slFare" min="0" max="300" value="14" step="0.5"
             oninput="document.getElementById('valFare').textContent=parseFloat(this.value).toFixed(2); debouncedPredict()">
    </div>

    <div class="form-group">
      <label>Siblings / Spouse aboard <span id="valSibSp">0</span></label>
      <input type="range" id="slSibSp" min="0" max="8" value="0"
             oninput="document.getElementById('valSibSp').textContent=this.value; debouncedPredict()">
    </div>

    <div class="form-group">
      <label>Parents / Children aboard <span id="valParch">0</span></label>
      <input type="range" id="slParch" min="0" max="6" value="0"
             oninput="document.getElementById('valParch').textContent=this.value; debouncedPredict()">
    </div>

    <div class="form-group">
      <label>Embarked Port <span id="valEmb">Southampton</span></label>
      <div class="select-group" style="grid-template-columns:1fr 1fr 1fr">
        <button class="btn-select active" id="btnES" onclick="setEmbarked('S','Southampton')">Southampton</button>
        <button class="btn-select" id="btnEC" onclick="setEmbarked('C','Cherbourg')">Cherbourg</button>
        <button class="btn-select" id="btnEQ" onclick="setEmbarked('Q','Queenstown')">Queenstown</button>
      </div>
    </div>

    <div class="form-group">
      <label>Title <span id="valTitle">Mr</span></label>
      <div class="select-group" style="grid-template-columns:1fr 1fr 1fr 1fr">
        <button class="btn-select active" id="btnTMr"   onclick="setTitle('Mr')">Mr</button>
        <button class="btn-select" id="btnTMrs"  onclick="setTitle('Mrs')">Mrs</button>
        <button class="btn-select" id="btnTMiss" onclick="setTitle('Miss')">Miss</button>
        <button class="btn-select" id="btnTRare" onclick="setTitle('Rare')">Rare</button>
      </div>
    </div>

    <div class="divider"></div>
    <button class="btn-predict" onclick="predict()">⚡ Run Prediction</button>
  </aside>

  <!-- RIGHT: Visualisations -->
  <section class="panel-viz">

    <!-- Porthole gauges -->
    <div class="porthole-section">
      <div class="porthole-card" id="cardRF">
        <h4>Random Forest</h4>
        <div class="porthole-wrap">
          <svg class="porthole-svg" viewBox="0 0 160 160" id="svgRF">
            <defs>
              <clipPath id="clipRF">
                <circle cx="80" cy="80" r="64"/>
              </clipPath>
            </defs>
            <!-- Water fill -->
            <rect id="waterRF" x="16" y="80" width="128" height="64"
                  clip-path="url(#clipRF)" fill="rgba(63,198,187,0.3)"
                  style="transition:y 0.7s ease, height 0.7s ease"/>
            <!-- Porthole ring -->
            <circle cx="80" cy="80" r="68" fill="none" stroke="rgba(201,168,76,0.6)" stroke-width="6"/>
            <circle cx="80" cy="80" r="64" fill="none" stroke="rgba(201,168,76,0.25)" stroke-width="2"/>
            <!-- Arc progress -->
            <circle id="arcRF" cx="80" cy="80" r="56"
                    fill="none" stroke="var(--teal)" stroke-width="5"
                    stroke-linecap="round"
                    stroke-dasharray="0 352"
                    transform="rotate(-90 80 80)"
                    style="transition: stroke-dasharray 0.7s ease, stroke 0.7s ease"/>
          </svg>
          <div class="porthole-label">
            <div class="porthole-pct" id="rfPct" style="color:var(--teal)">—</div>
            <div class="porthole-verdict" id="rfVerdict">awaiting</div>
          </div>
        </div>
      </div>

      <div class="porthole-card" id="cardLR">
        <h4>Logistic Regression</h4>
        <div class="porthole-wrap">
          <svg class="porthole-svg" viewBox="0 0 160 160" id="svgLR">
            <defs>
              <clipPath id="clipLR">
                <circle cx="80" cy="80" r="64"/>
              </clipPath>
            </defs>
            <rect id="waterLR" x="16" y="80" width="128" height="64"
                  clip-path="url(#clipLR)" fill="rgba(63,198,187,0.3)"
                  style="transition:y 0.7s ease, height 0.7s ease"/>
            <circle cx="80" cy="80" r="68" fill="none" stroke="rgba(201,168,76,0.6)" stroke-width="6"/>
            <circle cx="80" cy="80" r="64" fill="none" stroke="rgba(201,168,76,0.25)" stroke-width="2"/>
            <circle id="arcLR" cx="80" cy="80" r="56"
                    fill="none" stroke="var(--blue-mid)" stroke-width="5"
                    stroke-linecap="round"
                    stroke-dasharray="0 352"
                    transform="rotate(-90 80 80)"
                    style="transition: stroke-dasharray 0.7s ease, stroke 0.7s ease"/>
          </svg>
          <div class="porthole-label">
            <div class="porthole-pct" id="lrPct" style="color:var(--blue-mid)">—</div>
            <div class="porthole-verdict" id="lrVerdict">awaiting</div>
          </div>
        </div>
      </div>
    </div>

    <!-- Key metrics row -->
    <div class="cards-row">
      <div class="stat-card tooltip" data-tip="Average of both model probabilities">
        <div class="val" id="cEnsemble" style="color:var(--gold)">—</div>
        <div class="key">Ensemble Prob.</div>
      </div>
      <div class="stat-card">
        <div class="val" id="cFamilySize" style="color:var(--blue-mid)">—</div>
        <div class="key">Family Size</div>
      </div>
      <div class="stat-card">
        <div class="val" id="cIsAlone" style="color:var(--cream-dim)">—</div>
        <div class="key">Travelling Alone</div>
      </div>
      <div class="stat-card">
        <div class="val" id="cClass" style="color:var(--teal)">—</div>
        <div class="key">Class Avg. Survival</div>
      </div>
    </div>

    <!-- Charts row -->
    <div class="charts-row">
      <!-- Feature contribution -->
      <div class="chart-card">
        <h4>Feature Contributions</h4>
        <p class="sub">Which passenger attributes are driving this prediction</p>
        <div class="chart-wrap">
          <canvas id="contribChart"></canvas>
        </div>
      </div>

      <!-- Historical survival rates -->
      <div class="chart-card">
        <h4>Historical Survival Rates</h4>
        <p class="sub">Real data from the 891 training passengers</p>
        <div class="hist-grid" id="histGrid">
          <!-- filled by JS -->
        </div>
      </div>
    </div>

    <!-- Model performance -->
    <div class="chart-card">
      <h4>Model Performance — Validation Set</h4>
      <p class="sub">How well each model performs on unseen data (20% hold-out set)</p>
      <table class="perf-table" id="perfTable">
        <thead>
          <tr>
            <th>Model</th>
            <th>Accuracy</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1 Score</th>
            <th>ROC-AUC</th>
          </tr>
        </thead>
        <tbody id="perfBody">
          <tr><td colspan="6" style="color:var(--cream-dim);padding:12px 10px">Loading...</td></tr>
        </tbody>
      </table>
    </div>

  </section>
</main>

<script>
// ── State ─────────────────────────────────────────────────────────────────
const state = {
  sex: 'male', pclass: 3, embarked: 'S', title: 'Mr'
};
let survivalRates = {};
let contribChart  = null;
let debounceTimer = null;

// ── Selectors ─────────────────────────────────────────────────────────────
function setSex(v) {
  state.sex = v;
  document.getElementById('valSex').textContent = v === 'male' ? 'Male' : 'Female';
  document.getElementById('btnMale').className   = 'btn-select' + (v==='male'   ? ' active' : '');
  document.getElementById('btnFemale').className = 'btn-select' + (v==='female' ? ' active' : '');
  predict();
}

function setPclass(v) {
  state.pclass = v;
  document.getElementById('valPclass').textContent = v+'st/nd/rd'.split('/')[v-1];
  [1,2,3].forEach(p => {
    document.getElementById(`btnP${p}`).className = 'btn-select' + (p===v ? ' active' : '');
  });
  updateClassRate();
  predict();
}

function setEmbarked(code, name) {
  state.embarked = code;
  document.getElementById('valEmb').textContent = name;
  ['S','C','Q'].forEach(e => {
    document.getElementById(`btnE${e}`).className = 'btn-select' + (e===code ? ' active' : '');
  });
  predict();
}

function setTitle(t) {
  state.title = t;
  document.getElementById('valTitle').textContent = t;
  ['Mr','Mrs','Miss','Rare'].forEach(tt => {
    document.getElementById(`btnT${tt}`).className = 'btn-select' + (tt===t ? ' active' : '');
  });
  predict();
}

function debouncedPredict() {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(predict, 200);
}

// ── Build porthole arc ────────────────────────────────────────────────────
function setPorthole(id, prob, isRF) {
  const circ = 2 * Math.PI * 56; // r=56
  const dash  = circ * prob;
  const gap   = circ - dash;
  const arc   = document.getElementById(id === 'rf' ? 'arcRF' : 'arcLR');
  const water = document.getElementById(id === 'rf' ? 'waterRF' : 'waterLR');
  const pct   = document.getElementById(id === 'rf' ? 'rfPct' : 'lrPct');
  const verd  = document.getElementById(id === 'rf' ? 'rfVerdict' : 'lrVerdict');
  const card  = document.getElementById(id === 'rf' ? 'cardRF' : 'cardLR');

  const survived = prob >= 0.5;
  const color = survived ? 'var(--teal)' : 'var(--red)';
  const waterColor = survived ? 'rgba(63,198,187,0.25)' : 'rgba(224,90,82,0.2)';

  arc.style.strokeDasharray = `${dash} ${gap}`;
  arc.style.stroke = color;

  // Water fill: prob=1 → y=16 (full), prob=0 → y=144 (empty)
  const waterY = 16 + (1 - prob) * 128;
  const waterH = 144 - waterY + 16;
  water.setAttribute('y', waterY);
  water.setAttribute('height', waterH);
  water.style.fill = waterColor;

  pct.textContent  = (prob * 100).toFixed(1) + '%';
  pct.style.color  = color;
  verd.textContent = survived ? '✓ SURVIVES' : '✗ PERISHES';
  verd.style.color = color;

  // Pulse effect
  card.classList.remove('pulse');
  void card.offsetWidth;
  card.classList.add('pulse');
}

// ── Predict ───────────────────────────────────────────────────────────────
async function predict() {
  const body = {
    sex:      state.sex,
    pclass:   state.pclass,
    age:      document.getElementById('slAge').value,
    fare:     document.getElementById('slFare').value,
    sibsp:    document.getElementById('slSibSp').value,
    parch:    document.getElementById('slParch').value,
    embarked: state.embarked,
    title:    state.title,
  };

  try {
    const res  = await fetch('/api/predict', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(body)
    });
    const data = await res.json();
    if (data.error) return console.error(data.error);

    // Porthole gauges
    setPorthole('rf', data.rf_prob, true);
    setPorthole('lr', data.lr_prob, false);

    // Metric cards
    const ensemble = (data.rf_prob + data.lr_prob) / 2;
    const fs = parseInt(body.sibsp) + parseInt(body.parch) + 1;
    document.getElementById('cEnsemble').textContent  = (ensemble*100).toFixed(1)+'%';
    document.getElementById('cEnsemble').style.color  = ensemble>=0.5 ? 'var(--teal)' : 'var(--red)';
    document.getElementById('cFamilySize').textContent = fs;
    document.getElementById('cIsAlone').textContent    = fs===1 ? 'Yes' : 'No';

    updateClassRate();

    // Feature contribution chart
    updateContribChart(data.contribs);

  } catch(e) { console.error('Predict error:', e); }
}

// ── Feature Contribution Chart ────────────────────────────────────────────
function updateContribChart(contribs) {
  const labels = Object.keys(contribs).map(k => k.replace('Mean corpuscular ','').replace('_',' '));
  const values = Object.values(contribs);
  const colors = values.map(v => v >= 0 ? 'rgba(63,198,187,0.7)' : 'rgba(224,90,82,0.7)');

  // Sort by abs value descending, keep top 8
  const sorted = labels.map((l,i) => ({l, v:values[i], c:colors[i]}))
    .sort((a,b) => Math.abs(b.v) - Math.abs(a.v))
    .slice(0, 8);

  const ctx = document.getElementById('contribChart').getContext('2d');
  if (contribChart) contribChart.destroy();

  contribChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: sorted.map(x => x.l),
      datasets: [{
        data:            sorted.map(x => x.v),
        backgroundColor: sorted.map(x => x.v >= 0 ? 'rgba(63,198,187,0.7)' : 'rgba(224,90,82,0.7)'),
        borderColor:     sorted.map(x => x.v >= 0 ? 'var(--teal)' : 'var(--red)'),
        borderWidth: 1,
        borderRadius: 4,
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => ` Contribution: ${ctx.raw.toFixed(4)}`
          }
        }
      },
      scales: {
        x: {
          grid:  { color: 'rgba(255,255,255,0.05)' },
          ticks: { color: 'rgba(240,235,224,0.6)', font: { size: 10 } },
        },
        y: {
          grid:  { display: false },
          ticks: { color: 'rgba(240,235,224,0.7)', font: { size: 11 } },
        }
      }
    }
  });
}

// ── Historical Bars ───────────────────────────────────────────────────────
function buildHistGrid(rates) {
  survivalRates = rates;
  const groups = [
    { label: 'Overall', key: 'overall' },
    { label: 'Female',  key: 'female'  },
    { label: 'Male',    key: 'male'    },
    { label: '1st Cls', key: 'class1'  },
    { label: '3rd Cls', key: 'class3'  },
  ];
  const grid = document.getElementById('histGrid');
  grid.innerHTML = groups.map(g => {
    const pct = (rates[g.key] * 100).toFixed(0);
    const barH = Math.round(rates[g.key] * 56);
    const survived = rates[g.key] >= 0.5;
    return `
      <div class="hist-item">
        <div class="hist-bar-wrap">
          <div class="hist-bar ${survived?'survived':'died'}" style="height:${barH}px"></div>
        </div>
        <div class="hist-pct" style="color:${survived?'var(--teal)':'var(--red)'}">${pct}%</div>
        <div class="hist-lbl">${g.label}</div>
      </div>`;
  }).join('');
}

function updateClassRate() {
  const map = {1:'class1', 2:'class2', 3:'class3'};
  const key  = map[state.pclass];
  const val  = survivalRates[key];
  if (val !== undefined) {
    document.getElementById('cClass').textContent  = (val*100).toFixed(0)+'%';
    document.getElementById('cClass').style.color  = val>=0.5 ? 'var(--teal)' : 'var(--red)';
  }
}

// ── Model Performance Table ───────────────────────────────────────────────
function buildPerfTable(stats) {
  const metrics = ['accuracy','precision','recall','f1','roc_auc'];
  const colors  = ['var(--gold)','var(--teal)','var(--blue-mid)','var(--cream)','var(--gold-lite)'];
  const models  = [
    { name: '🌲 Random Forest', key: 'rf',     color: 'var(--teal)' },
    { name: '📈 Logistic Regression', key: 'logreg', color: 'var(--blue-mid)' },
  ];

  document.getElementById('perfBody').innerHTML = models.map(m => {
    const s = stats[m.key];
    return `<tr>
      <td style="color:${m.color};font-weight:600;font-family:var(--font-body)">${m.name}</td>
      ${metrics.map((k,i) => `<td>
        <div style="color:${colors[i]}">${(s[k]*100).toFixed(1)}%</div>
        <div class="perf-bar" style="width:${s[k]*100}%;background:${colors[i]};opacity:0.5"></div>
      </td>`).join('')}
    </tr>`;
  }).join('');
}

// ── Boot ──────────────────────────────────────────────────────────────────
async function init() {
  try {
    const res   = await fetch('/api/model-stats');
    const stats = await res.json();

    // Hero stats
    const rates = stats.survival_rates || {};
    document.getElementById('statOverall').textContent = ((rates.overall||0)*100).toFixed(0)+'%';
    document.getElementById('statFemale').textContent  = ((rates.female||0)*100).toFixed(0)+'%';
    document.getElementById('statMale').textContent    = ((rates.male||0)*100).toFixed(0)+'%';

    buildHistGrid(rates);
    buildPerfTable(stats);

    // Hide loader
    document.getElementById('loadingOverlay').classList.add('hidden');

    // Initial prediction
    predict();
  } catch(e) {
    console.error('Init error:', e);
    document.getElementById('loadingOverlay').innerHTML =
      '<div style="color:var(--red);font-family:var(--font-display);font-size:18px">⚠️ Could not connect to server</div>' +
      '<div style="color:var(--cream-dim);margin-top:8px">Make sure app.py is running on port 5000</div>';
  }
}

window.addEventListener('load', init);
</script>
</body>
</html>

"""

@app.route("/")
def index():
    return Response(FRONTEND_HTML, mimetype="text/html")
