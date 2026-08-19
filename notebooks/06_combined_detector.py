print("COMBINED DETECTOR STARTED")
import pandas as pd
import joblib

from transformers import pipeline


# ==========================================
# 1. LOAD RANDOM FOREST MODEL
# ==========================================

print("Loading Call AI model...")

call_model = joblib.load("models/spam_detector.pkl")

print("Call AI model loaded!")


# ==========================================
# 2. LOAD BERT NLP MODEL
# ==========================================

print("Loading Text AI model...")

text_model = pipeline(
    "text-classification",
    model="mrm8488/bert-tiny-finetuned-sms-spam-detection"
)

print("Text AI model loaded!")


# ==========================================
# 3. CALL INFORMATION
# ==========================================

call_data = pd.DataFrame([{
    "call_frequency": 15,
    "duration": 8,
    "reports": 12,
    "unknown": 1,
    "previous_spam": 1
}])


# ==========================================
# 4. CALL MODEL PREDICTION
# ==========================================

call_prediction = call_model.predict(call_data)[0]

call_probability = call_model.predict_proba(call_data)[0][1]


# ==========================================
# 5. TEXT INFORMATION
# ==========================================

text = """
Congratulations! You have won 50,000 rupees.
Please share your OTP to claim your prize.
"""


# ==========================================
# 6. TEXT MODEL PREDICTION
# ==========================================

text_result = text_model(text)[0]

text_label = text_result["label"]
text_probability = text_result["score"]


# ==========================================
# 7. TEXT SPAM SCORE
# ==========================================

# This model's label mapping should be checked
# before using it as a final production classifier.

if text_label == "LABEL_0":
    text_spam_score = text_probability
else:
    text_spam_score = 1 - text_probability


# ==========================================
# 8. COMBINE BOTH AI SCORES
# ==========================================

combined_score = (
    (call_probability * 0.5) +
    (text_spam_score * 0.5)
)


# ==========================================
# 9. FINAL DECISION
# ==========================================

if combined_score >= 0.75:

    final_result = "SPAM"
    risk_level = "HIGH"

elif combined_score >= 0.45:

    final_result = "SUSPICIOUS"
    risk_level = "MEDIUM"

else:

    final_result = "SAFE"
    risk_level = "LOW"


# ==========================================
# 10. DISPLAY RESULT
# ==========================================

print("\n================================")
print("       AI CALL SPAM DETECTOR")
print("================================")

print("\nCall AI Score:")
print(round(call_probability * 100, 2), "%")

print("\nText AI Score:")
print(round(text_spam_score * 100, 2), "%")

print("\nCombined AI Score:")
print(round(combined_score * 100, 2), "%")

print("\nFinal Prediction:")
print(final_result)

print("\nRisk Level:")
print(risk_level)

print("\n================================")