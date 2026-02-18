"""
FlightGuard AI - Entraînement du modèle de détection d'anomalies
Utilise Isolation Forest sur des features calculées par vol.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")


def compute_point_features(df):
    """Calcule des features par point de vol (deltas entre points consécutifs)."""
    df = df.sort_values(["flight_id", "point"]).copy()

    # Deltas
    for col in ["latitude", "longitude", "altitude", "speed", "heading"]:
        df[f"d_{col}"] = df.groupby("flight_id")[col].diff().fillna(0)

    # Valeurs absolues des deltas pour détecter les sauts
    df["abs_d_lat"] = df["d_latitude"].abs()
    df["abs_d_lon"] = df["d_longitude"].abs()
    df["abs_d_alt"] = df["d_altitude"].abs()
    df["abs_d_speed"] = df["d_speed"].abs()
    df["abs_d_heading"] = df["d_heading"].abs()

    # Accélération (delta du delta)
    df["accel"] = df.groupby("flight_id")["d_speed"].diff().fillna(0)

    return df


def compute_flight_features(df):
    """Calcule des features agrégées par vol (pour vue flotte)."""
    point_df = compute_point_features(df)

    agg = point_df.groupby("flight_id").agg(
        max_speed=("speed", "max"),
        mean_speed=("speed", "mean"),
        std_speed=("speed", "std"),
        max_alt=("altitude", "max"),
        std_alt=("altitude", "std"),
        max_d_lat=("abs_d_lat", "max"),
        max_d_lon=("abs_d_lon", "max"),
        max_d_alt=("abs_d_alt", "max"),
        max_d_speed=("abs_d_speed", "max"),
        max_d_heading=("abs_d_heading", "max"),
        mean_d_lat=("abs_d_lat", "mean"),
        mean_d_lon=("abs_d_lon", "mean"),
        mean_d_alt=("abs_d_alt", "mean"),
        max_accel=("accel", lambda x: x.abs().max()),
        n_points=("point", "count"),
        is_anomaly=("is_anomaly", "first"),
        anomaly_type=("anomaly_type", "first"),
        callsign=("callsign", "first"),
    ).reset_index()

    return agg


def train(flight_features):
    """Entraîne l'Isolation Forest sur les features de vol."""
    feature_cols = [
        "max_speed", "mean_speed", "std_speed",
        "max_alt", "std_alt",
        "max_d_lat", "max_d_lon", "max_d_alt", "max_d_speed", "max_d_heading",
        "mean_d_lat", "mean_d_lon", "mean_d_alt",
        "max_accel",
    ]

    X = flight_features[feature_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=0.15,
        random_state=42,
    )
    model.fit(X_scaled)

    # Prédictions
    preds = model.predict(X_scaled)
    scores = model.decision_function(X_scaled)

    flight_features["predicted_anomaly"] = (preds == -1).astype(int)
    flight_features["anomaly_score"] = -scores  # Plus c'est haut = plus suspect

    return model, scaler, feature_cols, flight_features


def evaluate(flight_features):
    """Affiche les métriques de détection."""
    real = flight_features["is_anomaly"].astype(int)
    pred = flight_features["predicted_anomaly"]

    tp = ((pred == 1) & (real == 1)).sum()
    fp = ((pred == 1) & (real == 0)).sum()
    fn = ((pred == 0) & (real == 1)).sum()
    tn = ((pred == 0) & (real == 0)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n  Precision : {precision:.0%}")
    print(f"  Recall    : {recall:.0%}")
    print(f"  F1-Score  : {f1:.0%}")
    print(f"  Détectés  : {tp} vrais positifs, {fp} faux positifs, {fn} manqués")

    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 50)
    print("  FlightGuard AI - Entraînement")
    print("=" * 50)

    # Charger
    csv_path = os.path.join(DATA_DIR, "flights.csv")
    if not os.path.exists(csv_path):
        print("ERREUR : lance d'abord  python generate_flights.py")
        return

    df = pd.read_csv(csv_path)
    print(f"\n{df['flight_id'].nunique()} vols chargés ({len(df)} points)")

    # Features par vol
    print("\nCalcul des features...")
    flight_features = compute_flight_features(df)

    # Entraînement
    print("Entraînement Isolation Forest...")
    model, scaler, feature_cols, flight_features = train(flight_features)

    # Évaluation
    print("\nRésultats :")
    metrics = evaluate(flight_features)

    # Sauvegarde modèle
    with open(os.path.join(MODEL_DIR, "model.pkl"), "wb") as f:
        pickle.dump(model, f)
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(MODEL_DIR, "feature_cols.pkl"), "wb") as f:
        pickle.dump(feature_cols, f)

    # Sauvegarde résultats
    flight_features.to_csv(os.path.join(DATA_DIR, "flights_results.csv"), index=False)

    # Sauvegarde features par point (pour le dashboard détaillé)
    point_df = compute_point_features(df)
    point_df.to_csv(os.path.join(DATA_DIR, "flights_points.csv"), index=False)

    print(f"\nModèle sauvé dans model/")
    print("Lance le dashboard :  streamlit run app.py")


if __name__ == "__main__":
    main()
