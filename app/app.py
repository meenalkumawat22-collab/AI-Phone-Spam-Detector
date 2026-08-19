from flask import Flask, render_template, request
import joblib
import pandas as pd
from transformers import pipeline

app = Flask(__name__, template_folder="../templates")

# Load Random Forest model
call_model = joblib.load("models/spam_detector.pkl")

# Load BERT NLP model
text_model = pipeline(
    "text-classification",
    model="mrm8488/bert-tiny-finetuned-sms-spam-detection"
)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get data from form
    call_frequency = int(request.form["call_frequency"])
    duration = float(request.form["duration"])
    reports = int(request.form["reports"])
    unknown = int(request.form["unknown"])
    previous_spam = int(request.form["previous_spam"])

    text = request.form["text"]

    # Prepare call data
    call_data = pd.DataFrame([{
        "call_frequency": call_frequency,
        "duration": duration,
        "reports": reports,
        "unknown": unknown,
        "previous_spam": previous_spam
    }])

    # Random Forest prediction
    call_probability = call_model.predict_proba(call_data)[0][1]

    # BERT text prediction
    text_result = text_model(text)[0]

    text_label = text_result["label"]
    text_probability = text_result["score"]

    # Temporary label mapping
    if text_label == "LABEL_0":
        text_spam_score = text_probability
    else:
        text_spam_score = 1 - text_probability

    # Combine AI scores
    combined_score = (
        call_probability * 0.5 +
        text_spam_score * 0.5
    )

    # Final decision
    if combined_score >= 0.75:
        result = "SPAM"
        risk = "HIGH"

    elif combined_score >= 0.45:
        result = "SUSPICIOUS"
        risk = "MEDIUM"

    else:
        result = "SAFE"
        risk = "LOW"

    return render_template(
        "result.html",
        result=result,
        risk=risk,
        score=round(combined_score * 100, 2),
        call_score=round(call_probability * 100, 2),
        text_score=round(text_spam_score * 100, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)