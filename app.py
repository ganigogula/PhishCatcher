from flask import Flask, render_template, request, jsonify
import joblib

app = Flask(__name__)

# Load model + vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    url = data["url"]

    # Convert URL → vector
    X = vectorizer.transform([url])

    # Predict
    prediction = model.predict(X)[0]

    result = "🔴 Phishing" if prediction == 1 else "🟢 Safe"

    return jsonify({"result": result})

if __name__ == "__main__":
    app.run(debug=True)