# Product Review Sentiment Analysis API

This project deploys a machine learning model that analyzes product reviews
and predicts sentiment (positive or negative).

## Project Structure
product_sentiment_api/
├── train_model.py
├── app.py
├── requirements.txt
├── README.md
└── models/
├── sentiment_model.pkl
└── vectorizer.pkl


## How to Train the Model

```bash
python train_model.py

## How to Run the API

python -m uvicorn app:app --reload

http://127.0.0.1:8000/docs