"""
FlightGuard AI v2.0 - Entraînement du modèle de détection d'anomalies
19 features · Isolation Forest · Importance des features · Metadata JSON
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")


# ---------------------------------------------------------------------------
# Feature engineering — niveau point
# ---------------------------------------------------------------------------
def compute_point_features(df):
    """Calcule les deltas inter-waypoints pour chaque vol."""
    df = df.sort_values(["flight_id", "point"]).copy()

    for col in ["latitude", "longitude", "altitude", "speed", "heading"]:
        df[f"d_{col}"] = df.groupby("flight_id")[col].diff().fillna(0)

    df["abs_d_lat"]     = df["d_latitude"].abs()
    df["abs_d_lon"]     = df["d_longitude"].abs()
    df["abs_d_alt"]     = df["d_altitude"].abs()
    df["abs_d_speed"]   = df["d_speed"].abs()
    df["abs_d_heading"] = df["d_heading"].abs()

    # Accélération (dérivée seconde de la vitesse)
    df["accel"] = df.groupby("flight_id")["d_speed"].diff().fillna(0)

    return df


# ---------------------------------------------------------------------------
# Feature engineering — niveau vol
# ---------------------------------------------------------------------------
def compute_flight_features(df):
    """Agrège les features point-niveau en features vol-niveau (19 features)."""
    point_df = compute_point_features(df)

    agg = point_df.groupby("flight_id").agg(
        # Vitesse
        max_speed   = ("speed",        "max"),
        mean_speed  = ("speed",        "mean"),
        std_speed   = ("speed",        "std"),
        p95_speed   = ("speed",        lambda x: x.quantile(0.95)),
        # Altitude
        max_alt     = ("altitude",     "max"),
        std_alt     = ("altitude",     "std"),
        # Deltas de position
        max_d_lat   = ("abs_d_lat",    "max"),
        max_d_lon   = ("abs_d_lon",    "max"),
        max_d_alt   = ("abs_d_alt",    "max"),
        max_d_speed = ("abs_d_speed",  "max"),
        max_d_heading = ("abs_d_heading", "max"),
        mean_d_lat  = ("abs_d_lat",    "mean"),
        mean_d_lon  = ("abs_d_lon",    "mean"),
        mean_d_alt  = ("abs_d_alt",    "mean"),
        std_d_heading = ("abs_d_heading", "std"),
        # Accélération
        max_accel   = ("accel",        lambda x: x.abs().max()),
        mean_accel  = ("accel",        lambda x: x.abs().mean()),
        # Métadonnées
        n_points    = ("point",        "count"),
        is_anomaly  = ("is_anomaly",   "first"),
        anomaly_type = ("anomaly_type", "first"),
        callsign    = ("callsign",     "first"),
    ).reset_index()

    # Taux de montée et descente (calculés séparément)
    climb_rates, descent_rates = [], []
    for fid, grp in point_df.groupby("flight_id"):
        grp = grp.sort_values("point")
        n   = len(grp)
        q25 = max(1, n // 4)
        q75 = min(n - 1, 3 * n // 4)

        climb_section   = grp.iloc[:q25]["d_altitude"]
        descent_section = grp.iloc[q75:]["d_altitude"]

        cr = climb_section[climb_section > 0].mean()
        dr = descent_section[descent_section < 0].abs().mean()

        climb_rates.append(cr if not np.isnan(cr) else 0.0)
        descent_rates.append(dr if not np.isnan(dr) else 0.0)

    agg["climb_rate"]   = climb_rates
    agg["descent_rate"] = descent_rates

    # Ajout de aircraft_type si disponible
    if "aircraft_type" in point_df.columns:
        at = point_df.groupby("flight_id")["aircraft_type"].first().reset_index()
        agg = agg.merge(at, on="flight_id", how="left")

    return agg


# ---------------------------------------------------------------------------
# Entraînement Isolation Forest
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "max_speed", "mean_speed", "std_speed", "p95_speed",
    "max_alt", "std_alt",
    "max_d_lat", "max_d_lon", "max_d_alt", "max_d_speed", "max_d_heading",
    "mean_d_lat", "mean_d_lon", "mean_d_alt", "std_d_heading",
    "max_accel", "mean_accel",
    "climb_rate", "descent_rate",
]


def train(flight_features):
    """Entraîne l'Isolation Forest et produit les prédictions + scores."""
    X = flight_features[FEATURE_COLS].fillna(0).values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=0.15,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    preds  = model.predict(X_scaled)
    scores = model.decision_function(X_scaled)

    flight_features = flight_features.copy()
    flight_features["predicted_anomaly"] = (preds == -1).astype(int)
    flight_features["anomaly_score"]     = -scores   # plus haut = plus suspect

    return model, scaler, FEATURE_COLS, flight_features


# ---------------------------------------------------------------------------
# Importance des features (Random Forest auxiliaire supervisé)
# ---------------------------------------------------------------------------
def compute_feature_importance(flight_features):
    """
    Entraîne un Random Forest supervisé sur les mêmes features pour
    estimer leur importance dans la discrimination anomalie/normal.
    """
    X = flight_features[FEATURE_COLS].fillna(0).values
    y = flight_features["is_anomaly"].astype(int).values

    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf.fit(X, y)

    return pd.DataFrame({
        "feature":    FEATURE_COLS,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def evaluate(flight_features):
    """Calcule et affiche les métriques de détection."""
    real = flight_features["is_anomaly"].astype(int)
    pred = flight_features["predicted_anomaly"]

    tp = int(((pred == 1) & (real == 1)).sum())
    fp = int(((pred == 1) & (real == 0)).sum())
    fn = int(((pred == 0) & (real == 1)).sum())
    tn = int(((pred == 0) & (real == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0)
    accuracy  = (tp + tn) / len(flight_features)

    print(f"  Precision : {precision:.0%}")
    print(f"  Recall    : {recall:.0%}")
    print(f"  F1-Score  : {f1:.0%}")
    print(f"  Accuracy  : {accuracy:.0%}")
    print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")

    return dict(
        precision=precision, recall=recall, f1=f1, accuracy=accuracy,
        tp=tp, fp=fp, fn=fn, tn=tn,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 55)
    print("  FlightGuard AI v2.0 — Entraînement du modèle")
    print("=" * 55)

    csv_path = os.path.join(DATA_DIR, "flights.csv")
    if not os.path.exists(csv_path):
        print("\n  ERREUR : lance d'abord  python generate_flights.py")
        return

    df       = pd.read_csv(csv_path)
    n_flights = df["flight_id"].nunique()
    n_anom    = df[df["is_anomaly"]]["flight_id"].nunique()
    print(f"\n  {n_flights} vols chargés ({n_anom} avec anomalie · {len(df):,} points)")

    print(f"\n  Calcul des {len(FEATURE_COLS)} features par vol...")
    flight_features = compute_flight_features(df)

    print("  Entraînement Isolation Forest (200 arbres)...")
    model, scaler, feature_cols, flight_features = train(flight_features)

    print("\n  Résultats :")
    metrics = evaluate(flight_features)

    print("\n  Calcul de l'importance des features (Random Forest)...")
    feat_imp = compute_feature_importance(flight_features)
    print("  Top 5 features :")
    for _, row in feat_imp.head(5).iterrows():
        print(f"    · {row['feature']:<22} {row['importance']:.4f}")

    # --- Sauvegarde modèle ---
    with open(os.path.join(MODEL_DIR, "model.pkl"),       "wb") as f:
        pickle.dump(model, f)
    with open(os.path.join(MODEL_DIR, "scaler.pkl"),      "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(MODEL_DIR, "feature_cols.pkl"), "wb") as f:
        pickle.dump(feature_cols, f)

    # --- Metadata JSON ---
    meta = {
        "version":       "2.0",
        "trained_at":    datetime.now().isoformat(),
        "model":         "IsolationForest",
        "n_estimators":  200,
        "contamination": 0.15,
        "n_flights":     n_flights,
        "n_anomalies":   n_anom,
        "n_features":    len(feature_cols),
        "features":      feature_cols,
        "precision":     round(metrics["precision"], 4),
        "recall":        round(metrics["recall"],    4),
        "f1":            round(metrics["f1"],        4),
        "accuracy":      round(metrics["accuracy"],  4),
    }
    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # --- Sauvegarde données ---
    flight_features.to_csv(
        os.path.join(DATA_DIR, "flights_results.csv"), index=False
    )
    feat_imp.to_csv(
        os.path.join(DATA_DIR, "feature_importances.csv"), index=False
    )
    point_df = compute_point_features(df)
    point_df.to_csv(
        os.path.join(DATA_DIR, "flights_points.csv"), index=False
    )

    print(f"\n  Modèle sauvé              → model/")
    print(f"  Feature importances       → data/feature_importances.csv")
    print(f"  Metadata                  → model/model_meta.json")
    print(f"\n  Lance le dashboard :")
    print(f"  streamlit run app.py")


if __name__ == "__main__":
    main()
