import joblib

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

url = "http://login-google-security.com"

X = vectorizer.transform([url])
prediction = model.predict(X)[0]

print("Prediction:", prediction)