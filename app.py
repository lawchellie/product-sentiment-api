from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Load trained artifacts
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

app = FastAPI(title="Product Review Sentiment API")

# Request schema
class ReviewRequest(BaseModel):
    review: str

# Response schema
class PredictionResponse(BaseModel):
    sentiment: str
    confidence: float

@app.post("/predict", response_model=PredictionResponse)
def predict_sentiment(data: ReviewRequest):
    X = vectorizer.transform([data.review])
    prob = model.predict_proba(X)[0][1]

    return {
        "sentiment": "positive" if prob >= 0.5 else "negative",
        "confidence": round(prob, 3)
    }