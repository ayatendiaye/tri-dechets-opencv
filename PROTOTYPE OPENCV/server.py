import io, os
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
CANDIDATES = [os.path.join(HERE, "models", "trash_model_ft.keras"),
              os.path.join(HERE, "models", "trash_model.keras")]
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]  # ordre alphabétique = ordre d'entraînement

path = next((p for p in CANDIDATES if os.path.exists(p)), None)
if path is None:
    raise SystemExit("Modèle introuvable : mettez trash_model_ft.keras dans le dossier 'models'.")
model = tf.keras.models.load_model(path)
print("Modèle chargé :", path)

app = Flask(__name__)

@app.route("/")
def index():
    return send_from_directory(HERE, "index.html")

@app.route("/health")
def health():
    return jsonify(ok=True, model=os.path.basename(path))

@app.route("/predict", methods=["POST"])
def predict():
    img = Image.open(io.BytesIO(request.data)).convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.array(img, dtype="float32"), 0)  # pas de /255 : le modèle normalise lui-même
    probs = model.predict(arr, verbose=0)[0]
    i = int(np.argmax(probs))
    return jsonify(label=CLASS_NAMES[i], conf=float(probs[i]))

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
