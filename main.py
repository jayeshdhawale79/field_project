import os
import warnings
from flask import Flask, jsonify, request, render_template
from flask_jwt_extended import JWTManager

import config
from src.utils import FoodDelivery

warnings.filterwarnings("ignore")


app = Flask(__name__)


app.config["JWT_SECRET_KEY"] = "super-secret-key"
jwt = JWTManager(app)


@app.route("/", methods=["GET"])
def home():
    return render_template("prediction.html")


@app.route("/prediction_api", methods=["POST"])
def prediction_api():
    data = request.json

    fd = FoodDelivery()
    prediction = fd.predict_time(data)

    return jsonify({
        "predicted_delivery_time": prediction
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))  # Azure provides PORT
    app.run(host="0.0.0.0", port=port)
