from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import numpy as np


# Training examples:
# [facial_state_encoded, facial_conf, behavioral_state_encoded, behavioral_conf]
X = [
    [0, 0.8, 0, 0.8],   # boredom + boredom
    [1, 0.9, 1, 0.8],   # confusion + confusion
    [2, 0.8, 2, 0.9],   # engagement + engagement
    [3, 0.9, 3, 0.8],   # frustration + frustration

    [2, 0.8, 1, 0.8],   # engagement + confusion -> engagement
    [3, 0.8, 1, 0.8],   # frustration + confusion -> frustration
    [0, 0.8, 2, 0.7],   # boredom + engagement -> engagement
    [1, 0.7, 0, 0.8],   # confusion + boredom -> confusion
]

y = [
    "boredom",
    "confusion",
    "engagement",
    "frustration",
    "engagement",
    "frustration",
    "engagement",
    "confusion"
]


label_encoder = LabelEncoder()
label_encoder.fit(["boredom", "confusion", "engagement", "frustration"])

X = np.array(X)

y_encoded = label_encoder.transform(y)

model = LogisticRegression()
model.fit(X, y_encoded)


def encode_state(state):
    return label_encoder.transform([state])[0]


def predict_final(facial, behavioral):
    features = np.array([[
        encode_state(facial["state"]),
        facial["confidence"],
        encode_state(behavioral["state"]),
        behavioral["confidence"]
    ]])

    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    predicted_label = label_encoder.inverse_transform([prediction])[0]
    confidence = max(probabilities)

    return {
        "state": predicted_label,
        "confidence": float(confidence),
        "source": ["facial", "behavioral"]
    }