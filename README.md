# 🚢 Titanic Survival Predictor — Workshop App

A full-stack Flask + HTML/JS web application that lets you interactively explore what a Titanic classification model learned.

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Place your saved model bundle
If you trained the model in Colab and saved `titanic_model_bundle.zip`, place it in the same folder as `app.py`. The app will load it automatically.

If you don't have it, no problem — the app will download the public Titanic dataset and train a fresh model on startup (takes ~10 seconds).

### 3. Run the app
```bash
python app.py
```

### 4. Open your browser
```
http://localhost:5000
```

---

## What the App Shows

| Section | What it teaches |
|---|---|
| **Porthole Gauges** | Survival probability from Random Forest & Logistic Regression — watch them update live |
| **Ensemble Probability** | How combining two models gives a more stable estimate |
| **Feature Contributions** | Which passenger attributes are driving *this specific* prediction |
| **Historical Survival Rates** | Real rates from the 891 training passengers — for context |
| **Model Performance Table** | Accuracy, Precision, Recall, F1, ROC-AUC side by side |

---

## Workshop Tips

- **Start with Sex** — the biggest single predictor. Show how the porthole changes.
- **Change Pclass** from 1st to 3rd — class privilege made survival 2× more likely.
- **Try: Female, 1st Class, Age 5** — nearly 100% survival predicted.
- **Try: Male, 3rd Class, Age 40** — near-certain model predicts death.
- **Show the Feature Contributions chart** — explain importance × feature value.
- **Compare RF vs LogReg** — they don't always agree. Why?

---

## File Structure
```
titanic_workshop_app/
├── app.py                    ← Flask backend (model + API)
├── requirements.txt
├── README.md
├── templates/
│   └── index.html            ← Full frontend (HTML + JS + CSS)
└── titanic_model_bundle.zip  ← (optional) your saved model from Colab
```
