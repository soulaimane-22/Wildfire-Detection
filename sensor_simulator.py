import paho.mqtt.client as mqtt
import json
import time
import random
import datetime

# ══════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════

BROKER_HOST = "localhost"
BROKER_PORT = 1883
TOPIC       = "wildfire/sensors"
INTERVAL    = 3  # secondes

# ══════════════════════════════════════════
# SCENARIOS DE SIMULATION
# ══════════════════════════════════════════

SCENARIOS = [
    {
        "name": "LOW",
        "temperature": (25, 35),
        "humidity":    (75, 95),
        "co":          (0.05, 0.2),
        "frp":         (1, 8),
        "confidence":  (10, 35),
        "weight": 30
    },
    {
        "name": "MEDIUM",
        "temperature": (35, 55),
        "humidity":    (40, 75),
        "co":          (0.2, 0.5),
        "frp":         (8, 25),
        "confidence":  (35, 65),
        "weight": 35
    },
    {
        "name": "HIGH",
        "temperature": (55, 80),
        "humidity":    (15, 40),
        "co":          (0.5, 0.9),
        "frp":         (25, 80),
        "confidence":  (65, 85),
        "weight": 25
    },
    {
        "name": "CRITICAL",
        "temperature": (80, 120),
        "humidity":    (5, 15),
        "co":          (0.9, 1.8),
        "frp":         (80, 500),
        "confidence":  (85, 100),
        "weight": 10
    }
]

# ══════════════════════════════════════════
# CALLBACKS MQTT
# ══════════════════════════════════════════

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("✅ Connecté au broker Mosquitto", flush=True)
    else:
        print(f"❌ Erreur connexion : code {rc}", flush=True)

def on_publish(client, userdata, mid):
    print(f"   📡 Message publié (id={mid})", flush=True)

# ══════════════════════════════════════════
# GENERATION DES DONNEES
# ══════════════════════════════════════════

def generate_sensor_data():
    weights  = [s["weight"] for s in SCENARIOS]
    scenario = random.choices(SCENARIOS, weights=weights, k=1)[0]

    temp     = round(random.uniform(*scenario["temperature"]), 2)
    humidity = round(random.uniform(*scenario["humidity"]), 2)
    co       = round(random.uniform(*scenario["co"]), 3)
    frp      = round(random.uniform(*scenario["frp"]), 2)
    conf     = round(random.uniform(*scenario["confidence"]), 1)

    bright   = round(temp + 273.15 + random.uniform(-3, 3), 2)
    bt31     = round(random.uniform(280, 310), 2)
    ratio    = round(bright / bt31, 4)

    return {
        "device_id":   "wildfire_sensor_01",
        "timestamp":   datetime.datetime.now().isoformat(),
        "temperature": temp,
        "humidity":    humidity,
        "co":          co,
        "frp":         frp,
        "confidence":  conf,
        "bright_t31":  bt31,
        "temp_ratio":  ratio,
        "scenario":    scenario["name"]
    }

# ══════════════════════════════════════════
# LANCEMENT
# ══════════════════════════════════════════

def main():
    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_publish = on_publish

    print(f"🔌 Connexion à {BROKER_HOST}:{BROKER_PORT}...", flush=True)
    client.connect(BROKER_HOST, BROKER_PORT, keepalive=60)
    client.loop_start()

    time.sleep(1)

    counter = 0
    print(f"🚀 Démarrage simulation — envoi toutes les {INTERVAL} secondes\n", flush=True)

    try:
        while True:
            counter += 1
            data    = generate_sensor_data()
            payload = json.dumps(data)

            result  = client.publish(TOPIC, payload, qos=1)

            print(f"[{counter}] {data['timestamp']}", flush=True)
            print(f"    Scénario   : {data['scenario']}", flush=True)
            print(f"    Temp       : {data['temperature']}°C", flush=True)
            print(f"    Humidity   : {data['humidity']}%", flush=True)
            print(f"    CO         : {data['co']}", flush=True)
            print(f"    FRP        : {data['frp']} MW", flush=True)
            print(f"    Topic      : {TOPIC}", flush=True)
            print(f"    Payload    : {payload[:80]}...", flush=True)
            print("-" * 50, flush=True)

            time.sleep(INTERVAL)

    except KeyboardInterrupt:
        print("\n⛔ Simulation arrêtée.", flush=True)
        client.loop_stop()
        client.disconnect()

if __name__ == "__main__":
    main()