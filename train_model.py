import pandas as pd
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# 1. Load dataset
data = pd.read_csv("amazon_baby.csv")

# 2. Create sentiment label
data["sentiment"] = data["rating"] >= 4

# 3. Handle missing reviews
data = data.dropna(subset=["review"])

# 4. Vectorize text
vectorizer = CountVectorizer(stop_words="english")
X = vectorizer.fit_transform(data["review"])

# 5. Labels
y = data["sentiment"]

# 6. Train-test split (optional but recommended)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 8. Save artifacts
joblib.dump(model, "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("✅ Model and vectorizer saved successfully")