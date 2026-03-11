from flask import Flask, render_template, request, jsonify
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")

def extract_features(url):
    return [
        len(url),                 # URL length
        url.count('.'),           # number of dots
        url.count('@'),           # @ symbol
        url.count('-'),           # hyphen
        url.count('https'),       # https presence
        url.count('http')         # http presence
    ]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    url = data["url"]

    features = extract_features(url)

    prediction = model.predict([features])[0]

    result = "Phishing" if prediction == 1 else "Safe"

    return jsonify({"result": result})

if __name__ == "__main__":
    app.run(debug=True)