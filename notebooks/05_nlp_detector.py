from transformers import pipeline

print("Loading AI model...")

classifier = pipeline(
    "text-classification",
    model="mrm8488/bert-tiny-finetuned-sms-spam-detection"
)

text = """
Congratulations! You have won 50,000 rupees.
Please share your OTP to claim your prize.
"""

result = classifier(text)

print("\n===== NLP SPAM DETECTOR =====")
print("Text:", text)
print("AI Result:", result)