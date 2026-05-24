import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import os
import glob

print("=== Démarrage train_model.py ===", flush=True)

# ══════════════════════════════════════════
# 1. CHARGEMENT DES CSV
# ══════════════════════════════════════════

dataset_path = os.path.expanduser("~/wildfire-iot/dataset")
csv_files = glob.glob(os.path.join(dataset_path, "*.csv"))

print(f"Fichiers trouvés : {len(csv_files)}", flush=True)

dataframes = []
for f in csv_files:
    df = pd.read_csv(f)
    pays = os.path.basename(f).replace("modis_2024_", "").replace(".csv", "")
    df["pays"] = pays
    dataframes.append(df)
    print(f"  ✅ {pays} : {len(df)} lignes", flush=True)

data = pd.concat(dataframes, ignore_index=True)
print(f"\nTotal lignes : {len(data)}", flush=True)

# ══════════════════════════════════════════
# 2. FILTRAGE
# ══════════════════════════════════════════

data = data[data["type"] == 0].copy()
data = data[["brightness", "bright_t31", "confidence", "frp"]].copy()
data = data.dropna()
print(f"Lignes après nettoyage : {len(data)}", flush=True)

# ══════════════════════════════════════════
# 3. SIMULATION AVEC BRUIT
# ══════════════════════════════════════════

np.random.seed(42)

frp_norm = (data["frp"] - data["frp"].min()) / (data["frp"].max() - data["frp"].min())
conf_norm = data["confidence"] / 100.0

data["humidity"] = 90 - (frp_norm * 75) - (conf_norm * 10) + np.random.normal(0, 8, len(data))
data["humidity"] = data["humidity"].clip(5, 100)

data["co"] = 0.1 + (frp_norm * 1.2) + (conf_norm * 0.3) + np.random.normal(0, 0.15, len(data))
data["co"] = data["co"].clip(0.05, 2.0)

data["temp_c"] = data["brightness"] - 273.15 + np.random.normal(0, 3, len(data))
data["temp_ratio"] = data["brightness"] / data["bright_t31"]

# Ajouter du bruit sur frp et confidence
data["frp_noisy"] = data["frp"] + np.random.normal(0, data["frp"] * 0.15)
data["frp_noisy"] = data["frp_noisy"].clip(0, None)
data["conf_noisy"] = data["confidence"] + np.random.normal(0, 8)
data["conf_noisy"] = data["conf_noisy"].clip(0, 100)

print("Features simulées ✅", flush=True)

# ══════════════════════════════════════════
# 4. CREATION DU LABEL
# ══════════════════════════════════════════

def create_label(row):
    frp        = row["frp"]
    confidence = row["confidence"]
    brightness = row["brightness"]

    if (frp >= 80 and confidence >= 85) or (frp >= 150):
        return "CRITICAL"
    elif (frp >= 25 and confidence >= 65) or (frp >= 50 and confidence >= 50):
        return "HIGH"
    elif (frp >= 8 and confidence >= 35) or brightness >= 340:
        return "MEDIUM"
    else:
        return "LOW"

data["risk_level"] = data.apply(create_label, axis=1)

print("\nDistribution des niveaux de risque :", flush=True)
print(data["risk_level"].value_counts(), flush=True)

# ══════════════════════════════════════════
# 5. GRAPHE 1 — Distribution des features
# ══════════════════════════════════════════

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Distribution des features par niveau de risque", fontsize=14)

colors = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red", "CRITICAL": "darkred"}

for level, color in colors.items():
    subset = data[data["risk_level"] == level]
    axes[0, 0].hist(subset["temp_c"],     alpha=0.5, label=level, color=color, bins=50)
    axes[0, 1].hist(subset["humidity"],   alpha=0.5, label=level, color=color, bins=50)
    axes[0, 2].hist(subset["co"],         alpha=0.5, label=level, color=color, bins=50)
    axes[1, 0].hist(subset["frp"],        alpha=0.5, label=level, color=color, bins=50)
    axes[1, 1].hist(subset["confidence"], alpha=0.5, label=level, color=color, bins=50)
    axes[1, 2].hist(subset["bright_t31"], alpha=0.5, label=level, color=color, bins=50)

axes[0, 0].set_title("Température (°C)") ; axes[0, 0].legend()
axes[0, 1].set_title("Humidité (%)")     ; axes[0, 1].legend()
axes[0, 2].set_title("CO")               ; axes[0, 2].legend()
axes[1, 0].set_title("FRP (MW)")         ; axes[1, 0].legend()
axes[1, 1].set_title("Confidence (%)")   ; axes[1, 1].legend()
axes[1, 2].set_title("Bright_T31 (K)")   ; axes[1, 2].legend()

plt.tight_layout()
plt.savefig(os.path.expanduser("~/wildfire-iot/graph_distribution.png"), dpi=150)
plt.close()
print("Graphe 1 sauvegardé ✅", flush=True)

# ══════════════════════════════════════════
# 6. GRAPHE 2 — Correlation heatmap
# ══════════════════════════════════════════

plt.figure(figsize=(8, 6))
corr = data[["temp_c", "humidity", "co", "frp", "confidence", "bright_t31"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Corrélation entre les features")
plt.tight_layout()
plt.savefig(os.path.expanduser("~/wildfire-iot/graph_correlation.png"), dpi=150)
plt.close()
print("Graphe 2 sauvegardé ✅", flush=True)

# ══════════════════════════════════════════
# 7. ENTRAINEMENT
# ══════════════════════════════════════════

X = data[["temp_c", "humidity", "co", "bright_t31", "temp_ratio", "frp_noisy", "conf_noisy"]]
y = data["risk_level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nEntraînement : {len(X_train)} lignes", flush=True)
print(f"Test         : {len(X_test)} lignes", flush=True)
print("\nEntraînement du modèle Random Forest...", flush=True)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    random_state=42,
    class_weight="balanced",
    min_samples_leaf=3,
    max_features="sqrt",
    n_jobs=-1
)

model.fit(X_train, y_train)
print("Modèle entraîné ✅", flush=True)

# ══════════════════════════════════════════
# 8. EVALUATION
# ══════════════════════════════════════════

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy : {acc * 100:.2f}%", flush=True)
print("\nRapport de classification :", flush=True)
print(classification_report(y_test, y_pred), flush=True)

# ══════════════════════════════════════════
# 9. GRAPHE 3 — Matrice de confusion
# ══════════════════════════════════════════

plt.figure(figsize=(8, 6))
labels = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
cm = confusion_matrix(y_test, y_pred, labels=labels)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.title(f"Matrice de confusion — Accuracy: {acc*100:.2f}%")
plt.ylabel("Réel")
plt.xlabel("Prédit")
plt.tight_layout()
plt.savefig(os.path.expanduser("~/wildfire-iot/graph_confusion.png"), dpi=150)
plt.close()
print("Graphe 3 sauvegardé ✅", flush=True)

# ══════════════════════════════════════════
# 10. GRAPHE 4 — Importance des features
# ══════════════════════════════════════════

plt.figure(figsize=(8, 5))
importances = pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values().plot(kind="barh", color="steelblue")
plt.title("Importance des features")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(os.path.expanduser("~/wildfire-iot/graph_importance.png"), dpi=150)
plt.close()
print("Graphe 4 sauvegardé ✅", flush=True)

# ══════════════════════════════════════════
# 11. SAUVEGARDE DU MODELE
# ══════════════════════════════════════════

model_path = os.path.expanduser("~/wildfire-iot/wildfire_model.pkl")
joblib.dump(model, model_path)
print(f"\nModèle sauvegardé → {model_path} ✅", flush=True)
print("=== Terminé avec succès ===", flush=True)