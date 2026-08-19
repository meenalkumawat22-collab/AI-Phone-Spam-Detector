import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# 1. Load dataset

data = pd.read_csv("dataset/call_data.csv")

# 2. Features
X = data[
    [
        "call_frequency",
        "duration",
        "reports",
        "unknown",
        "previous_spam"
    ]
]


# 3. Target
y = data["label"]


# 4. Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 5. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# 6. Train model
model.fit(X_train, y_train)


# 7. Make predictions
y_pred = model.predict(X_test)


# 8. Check accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Training Completed!")
print("Accuracy:", accuracy)


# 9. Detailed performance
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# 10. Save model
joblib.dump(model, "models/spam_detector.pkl")

print("\nModel saved successfully!")