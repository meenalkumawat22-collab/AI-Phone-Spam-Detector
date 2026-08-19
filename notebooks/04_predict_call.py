import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/spam_detector.pkl")

# Example call data
call = pd.DataFrame([{
    "call_frequency": 15,
    "duration": 8,
    "reports": 12,
    "unknown": 1,
    "previous_spam": 1
}])

# Prediction
prediction = model.predict(call)[0]

# Probability
probability = model.predict_proba(call)[0][1]

# Convert probability to percentage
spam_probability = probability * 100

# Final result
if prediction == 1:
    result = "SPAM"

    if spam_probability >= 80:
        risk = "HIGH"
    elif spam_probability >= 50:
        risk = "MEDIUM"
    else:
        risk = "LOW"

else:
    result = "SAFE"
    risk = "LOW"


print("===== AI CALL ANALYSIS =====")
print("Prediction:", result)
print("Spam Probability:", round(spam_probability, 2), "%")
print("Risk Level:", risk)