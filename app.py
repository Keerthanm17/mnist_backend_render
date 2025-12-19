# app.py
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import io
import cv2
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# --------------------------------------------------
# Load the trained model (LOCAL FILE)
# --------------------------------------------------
try:
    model = load_model("model/mnist_model_best.h5")
    print("Model loaded successfully.")
except Exception as e:
    print("Warning: Could not load model:", e)
    model = None


def preprocess_image(img_bytes):
    """Enhanced preprocessing for MNIST model"""
    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("L")
        img_array = np.array(img)

        img_mean = np.mean(img_array)

        # Invert if background is white
        if img_mean > 127:
            img_array = 255 - img_array

        # Otsu threshold
        _, img_array = cv2.threshold(
            img_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        coords = cv2.findNonZero(img_array)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            padding = int(max(w, h) * 0.2)

            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(img_array.shape[1] - x, w + 2 * padding)
            h = min(img_array.shape[0] - y, h + 2 * padding)

            img_array = img_array[y:y+h, x:x+w]

        img = Image.fromarray(img_array)

        size = max(img.size)
        new_img = Image.new("L", (size, size), color=0)

        paste_x = (size - img.size[0]) // 2
        paste_y = (size - img.size[1]) // 2
        new_img.paste(img, (paste_x, paste_y))

        new_img = new_img.resize((28, 28), Image.Resampling.LANCZOS)

        img_array = np.array(new_img).astype("float32") / 255.0

        img_array = cv2.GaussianBlur(img_array, (3, 3), 0)

        if img_array.max() > 0:
            img_array = img_array / img_array.max()

        img_array = img_array.reshape(1, 28, 28, 1)
        return img_array

    except Exception as e:
        print("Preprocessing error:", e)
        return None


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    if not request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = next(iter(request.files.values()))
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    img_array = preprocess_image(file.read())
    if img_array is None:
        return jsonify({"error": "Image processing failed"}), 400

    predictions = model.predict(img_array, verbose=0)
    predicted_digit = int(np.argmax(predictions))
    confidence = float(np.max(predictions))

    top_3_indices = np.argsort(predictions[0])[-3:][::-1]
    top_3 = [
        {"digit": int(i), "confidence": float(predictions[0][i])}
        for i in top_3_indices
    ]

    return jsonify({
        "prediction": predicted_digit,
        "confidence": confidence,
        "top_3": top_3,
        "all_predictions": predictions[0].tolist()
    })


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None
    })


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "MNIST Digit Recognition API",
        "usage": "POST an image file to /predict",
        "endpoints": {
            "GET /": "API info",
            "GET /health": "Health check",
            "POST /predict": "Digit prediction"
        }
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
