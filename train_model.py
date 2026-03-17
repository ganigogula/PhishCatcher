import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

print("🚀 Starting training...")

data = pd.read_csv("dataset.csv")

print("✅ Data loaded")
print(data.head())

# Convert text → numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["url"])
y = data["label"]

print("✅ Vectorization done")

# Train model
model = RandomForestClassifier()
model.fit(X, y)

print("✅ Model trained")

# Save files
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Files saved")

# 🔍 CHECK FILE SIZE
print("model.pkl size:", os.path.getsize("model.pkl"))
print("vectorizer.pkl size:", os.path.getsize("vectorizer.pkl"))