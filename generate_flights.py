"""
FlightGuard AI v2.0 - Génération de données de vol
Crée des trajectoires réalistes au-dessus de la France avec des anomalies injectées.
120 vols · 6 types d'anomalies · types d'aéronefs · callsigns réalistes
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

AIRPORTS = [
    ("Istres (Dassault)", 43.5224, 4.9239),
    ("Paris CDG",         49.0097, 2.5479),
    ("Marseille",         43.4393, 5.2214),
    ("Nice",              43.6584, 7.2159),
    ("Toulouse",          43.6293, 1.3678),
    ("Lyon",              45.7256, 5.0811),
    ("Bordeaux",          44.8283, -0.7156),
    ("Nantes",            47.1532, -1.6108),
    ("Strasbourg",        48.5383, 7.6282),
    ("Montpellier",       43.5762, 3.9630),
    ("Rennes",            48.0694, -1.7314),
    ("Brest",             48.4478, -4.4186),
]

AIRCRAFT_TYPES = [
    "Rafale C", "Rafale M", "Falcon 8X", "Falcon 6X",
    "Neuron", "ATL2", "Alpha Jet",
]

CALLSIGN_PREFIXES_NORMAL  = ["DTB", "DAV", "FAL", "CEV", "RFF", "GRD"]
CALLSIGN_PREFIXES_ANOMALY = ["ANOM", "ALRT", "IREG", "ERR"]


# ---------------------------------------------------------------------------
# Génération d'un vol normal
# ---------------------------------------------------------------------------
def make_normal_flight(flight_id, origin, dest, n_points):
    """Génère une trajectoire de vol avec un profil altitude/vitesse réaliste."""
    lats = np.linspace(origin[1], dest[1], n_points)
    lons = np.linspace(origin[2], dest[2], n_points)

    # Profil altitude : montée → croisière → descente
    cruise_alt   = np.random.uniform(9_000, 11_500)
    climb_end    = int(n_points * 0.22)
    descent_start = int(n_points * 0.78)

    alt = np.zeros(n_points)
    alt[:climb_end]         = np.linspace(0, cruise_alt, climb_end)
    alt[climb_end:descent_start] = cruise_alt
    alt[descent_start:]     = np.linspace(cruise_alt, 0, n_points - descent_start)

    # Profil vitesse
    cruise_speed = np.random.uniform(220, 265)
    speed = np.full(n_points, cruise_speed)
    speed[:climb_end]    = np.linspace(80, cruise_speed, climb_end)
    speed[descent_start:] = np.linspace(cruise_speed, 70, n_points - descent_start)

    # Bruit naturel réaliste
    lats  += np.random.normal(0, 0.003, n_points)
    lons  += np.random.normal(0, 0.003, n_points)
    alt   += np.random.normal(0, 25,    n_points)
    speed += np.random.normal(0, 3,     n_points)

    # Calcul du cap (heading)
    heading = np.zeros(n_points)
    for i in range(1, n_points):
        heading[i] = (
            np.degrees(np.arctan2(lons[i] - lons[i - 1], lats[i] - lats[i - 1])) + 360
        ) % 360
    heading[0] = heading[1]

    return lats, lons, np.clip(alt, 0, None), np.clip(speed, 0, None), heading


# ---------------------------------------------------------------------------
# Injection d'anomalie
# ---------------------------------------------------------------------------
def inject_anomaly(lats, lons, alt, speed, heading, n_points):
    """
    Injecte l'une des 6 anomalies possibles dans une trajectoire.

    Types :
      deviation      — déviation latérale soudaine
      altitude_drop  — chute d'altitude brutale
      speed_spike    — pic de vitesse anormal
      gps_jump       — saut GPS
      engine_failure — perte vitesse + chute altitude combinées
      nav_error      — oscillation erratique du cap
    """
    atype = np.random.choice([
        "deviation", "altitude_drop", "speed_spike",
        "gps_jump", "engine_failure", "nav_error",
    ])

    climb_end      = int(n_points * 0.22)
    descent_start  = int(n_points * 0.78)
    mid_start      = max(climb_end + 2, n_points // 3)
    mid_end        = min(descent_start - 2, 2 * n_points // 3)

    if mid_start >= mid_end:
        mid_end = mid_start + 1

    if atype == "deviation":
        s = np.random.randint(mid_start, mid_end)
        d = min(14, n_points - s)
        lats[s:s + d] += np.random.uniform(0.8, 2.2)
        lons[s:s + d] += np.random.uniform(0.8, 2.2)

    elif atype == "altitude_drop":
        s = np.random.randint(mid_start, mid_end)
        d = min(10, n_points - s)
        alt[s:s + d] -= np.random.uniform(3_000, 5_500)
        alt = np.clip(alt, 0, None)

    elif atype == "speed_spike":
        s = np.random.randint(mid_start, mid_end)
        d = min(12, n_points - s)
        speed[s:s + d] *= np.random.uniform(2.0, 3.2)

    elif atype == "gps_jump":
        idx = np.random.randint(mid_start, mid_end)
        lats[idx] += np.random.uniform(3.0, 6.5)
        lons[idx] += np.random.uniform(3.0, 6.5)

    elif atype == "engine_failure":
        # Chute d'altitude + réduction vitesse simultanées (panne moteur simulée)
        s = np.random.randint(mid_start, mid_end)
        d = min(18, n_points - s)
        drop = np.random.uniform(4_500, 7_000)
        alt[s:s + d]   -= np.linspace(0, drop, d)
        speed[s:s + d] *= np.linspace(1.0, np.random.uniform(0.25, 0.45), d)
        alt   = np.clip(alt,   0, None)
        speed = np.clip(speed, 0, None)

    elif atype == "nav_error":
        # Oscillation erratique du cap (erreur de navigation)
        s = np.random.randint(mid_start, mid_end)
        d = min(22, n_points - s)
        amplitude = np.random.uniform(45, 100)
        heading[s:s + d] += amplitude * np.sin(np.linspace(0, 5 * np.pi, d))

    return lats, lons, alt, speed, heading, atype


# ---------------------------------------------------------------------------
# Dataset principal
# ---------------------------------------------------------------------------
def generate_dataset(n_normal=100, n_anomaly=20):
    """Génère le dataset complet avec n_normal + n_anomaly vols."""
    np.random.seed(42)
    rows = []

    for i in range(n_normal + n_anomaly):
        is_anomaly = i >= n_normal

        # Origine et destination différentes
        origin = AIRPORTS[np.random.randint(len(AIRPORTS))]
        dest   = AIRPORTS[np.random.randint(len(AIRPORTS))]
        while dest == origin:
            dest = AIRPORTS[np.random.randint(len(AIRPORTS))]

        n_pts    = np.random.randint(65, 130)
        aircraft = np.random.choice(AIRCRAFT_TYPES)
        prefix   = (
            np.random.choice(CALLSIGN_PREFIXES_ANOMALY) if is_anomaly
            else np.random.choice(CALLSIGN_PREFIXES_NORMAL)
        )
        callsign = f"{prefix}{i:03d}"

        lats, lons, alt, speed, heading = make_normal_flight(i, origin, dest, n_pts)

        anomaly_type = "normal"
        if is_anomaly:
            lats, lons, alt, speed, heading, anomaly_type = inject_anomaly(
                lats, lons, alt, speed, heading, n_pts
            )

        for j in range(n_pts):
            rows.append({
                "flight_id":    i,
                "callsign":     callsign,
                "aircraft_type": aircraft,
                "point":        j,
                "latitude":     round(lats[j],    5),
                "longitude":    round(lons[j],    5),
                "altitude":     round(alt[j],      1),
                "speed":        round(speed[j],    1),
                "heading":      round(heading[j],  1),
                "is_anomaly":   is_anomaly,
                "anomaly_type": anomaly_type,
                "origin":       origin[0],
                "destination":  dest[0],
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 55)
    print("  FlightGuard AI v2.0 — Génération des données")
    print("=" * 55)
    print("\n  Génération des trajectoires...")

    df = generate_dataset(n_normal=100, n_anomaly=20)

    out = os.path.join(DATA_DIR, "flights.csv")
    df.to_csv(out, index=False)

    n_flights = df["flight_id"].nunique()
    n_anom    = df[df["is_anomaly"]]["flight_id"].nunique()
    types     = df[df["is_anomaly"]]["anomaly_type"].value_counts().to_dict()
    aircrafts = df["aircraft_type"].nunique()

    print(f"\n  {n_flights} vols générés ({n_anom} avec anomalie)")
    print(f"  Types d'aéronefs : {aircrafts} modèles")
    print(f"  Types d'anomalies :")
    for t, c in types.items():
        print(f"    · {t:<18} {c} vols")
    print(f"\n  {len(df):,} points de trajectoire au total")
    print(f"  Sauvegardé : {out}")
    print(f"\n  Étape suivante : python train_model.py")


if __name__ == "__main__":
    main()
