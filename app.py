import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "logistic.pkl")

app = Flask(__name__)

# ---- Load model once at startup -------------------------------------------
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Feature order must match training exactly
FEATURES = list(getattr(model, "feature_names_in_", [
    "scholarship", "high_school_gpa", "admission_score", "attendance_pct",
    "study_hours_week", "part_time_job_hours", "lms_logins_week",
    "stress_index", "sem1_gpa", "sem1_credits_passed_pct", "sem2_gpa",
    "final_gpa",
]))

# Class 1 is treated as "at risk". Change this if your label means something else.
POSITIVE_LABEL = "At risk"
NEGATIVE_LABEL = "On track"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify(status="ok")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form.to_dict()

    values, missing = {}, []
    for name in FEATURES:
        raw = data.get(name)
        if raw is None or str(raw).strip() == "":
            missing.append(name)
            continue
        try:
            values[name] = float(raw)
        except ValueError:
            return jsonify(error=f"'{name}' must be a number."), 400

    if missing:
        return jsonify(error="Missing values: " + ", ".join(missing)), 400

    row = pd.DataFrame([[values[n] for n in FEATURES]], columns=FEATURES)
    prob = float(model.predict_proba(row)[0][1])
    label = POSITIVE_LABEL if prob >= 0.5 else NEGATIVE_LABEL

    return jsonify(
        probability=round(prob, 4),
        percent=round(prob * 100, 1),
        label=label,
        at_risk=prob >= 0.5,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
