from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# ══════════════════════════════════════════
# CHARGEMENT DU MODELE
# ══════════════════════════════════════════

model_path = os.path.expanduser("~/wildfire-iot/wildfire_model.pkl")
model = joblib.load(model_path)
print("✅ Modèle chargé depuis", model_path, flush=True)

# ══════════════════════════════════════════
# ROUTE PRINCIPALE — Prédiction
# ══════════════════════════════════════════

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Extraction des valeurs
        temp_c      = float(data["temperature"])
        humidity    = float(data["humidity"])
        co          = float(data["co"])
        bright_t31  = float(data.get("bright_t31", 290.0))
        temp_ratio  = float(data.get("temp_ratio", (temp_c + 273.15) / bright_t31))
        frp_noisy   = float(data.get("frp", 10.0))
        conf_noisy  = float(data.get("confidence", 50.0))

        # Préparation des features
        features = np.array([[temp_c, humidity, co, bright_t31,
                               temp_ratio, frp_noisy, conf_noisy]])

        # Prédiction
        prediction  = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        classes     = model.classes_

        proba_dict = {cls: round(float(prob), 4)
                      for cls, prob in zip(classes, probabilities)}

        # Niveau d'alerte
        alerts = {
            "LOW":      {"color": "green",  "message": "Risque faible — surveillance normale"},
            "MEDIUM":   {"color": "orange", "message": "Risque modéré — surveillance accrue"},
            "HIGH":     {"color": "red",    "message": "Risque élevé — alerte déclenchée !"},
            "CRITICAL": {"color": "darkred","message": "CRITIQUE — intervention immédiate !"}
        }

        return jsonify({
            "status":       "success",
            "risk_level":   prediction,
            "alert":        alerts[prediction],
            "probabilities": proba_dict,
            "input": {
                "temperature": temp_c,
                "humidity":    humidity,
                "co":          co
            }
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

# ══════════════════════════════════════════
# ROUTE HEALTH CHECK
# ══════════════════════════════════════════

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":  "running",
        "model":   "wildfire_model.pkl",
        "version": "1.0"
    })

# ══════════════════════════════════════════
# LANCEMENT
# ══════════════════════════════════════════

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)