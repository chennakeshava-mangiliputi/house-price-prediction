from flask import Flask, request, jsonify, send_file
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Serve index.html (even without templates folder)
@app.route("/")
def home():
    print("INDEX ROUTE REACHED — USING SEND_FILE")   # debug print
    return send_file("index.html")
@app.route("/style.css")
def css():
    return send_file("style.css")


@app.route("/predict", methods=["POST"])
def predict():
    area = float(request.form["area"])
    bedrooms = float(request.form["bedrooms"])
    bathrooms = float(request.form["bathrooms"])

    features = np.array([[area, bedrooms, bathrooms]])
    prediction = model.predict(features)[0]

    return jsonify({"predicted_price": round(prediction, 2)})

if __name__ == "__main__":
    app.run(debug=True)
