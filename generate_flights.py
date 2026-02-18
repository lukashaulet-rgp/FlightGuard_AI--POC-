"""
FlightGuard AI - Génération de données de vol
Crée des trajectoires réalistes au-dessus de la France avec des anomalies injectées.
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# Aéroports / bases (nom, lat, lon)
AIRPORTS = [
    ("Istres (Dassault)", 43.5224, 4.9239),
    ("Paris CDG", 49.0097, 2.5479),
    ("Marseille", 43.4393, 5.2214),
    ("Nice", 43.6584, 7.2159),
    ("Toulouse", 43.6293, 1.3678),
    ("Lyon", 45.7256, 5.0811),
    ("Bordeaux", 44.8283, -0.7156),
    ("Nantes", 47.1532, -1.6108),
    ("Strasbourg", 48.5383, 7.6282),
]


def make_normal_flight(flight_id, origin, dest, n_points):
    """Génère une trajectoire de vol normale."""
    lats = np.linspace(origin[1], dest[1], n_points)
    lons = np.linspace(origin[2], dest[2], n_points)

    # Profil altitude : montée - croisière - descente
    cruise = np.random.uniform(9000, 11500)
    climb = int(n_points * 0.2)
    descent = int(n_points * 0.8)
    alt = np.zeros(n_points)
    alt[:climb] = np.linspace(0, cruise, climb)
    alt[climb:descent] = cruise
    alt[descent:] = np.linspace(cruise, 0, n_points - descent)

    # Vitesse
    speed = np.full(n_points, np.random.uniform(220, 260))
    speed[:climb] = np.linspace(80, speed[climb], climb)
    speed[descent:] = np.linspace(speed[descent - 1], 70, n_points - descent)

    # Petit bruit naturel
    lats += np.random.normal(0, 0.003, n_points)
    lons += np.random.normal(0, 0.003, n_points)
    alt += np.random.normal(0, 30, n_points)
    speed += np.random.normal(0, 3, n_points)

    # Heading
    heading = np.zeros(n_points)
    for i in range(1, n_points):
        heading[i] = (np.degrees(np.arctan2(lons[i] - lons[i-1], lats[i] - lats[i-1])) + 360) % 360
    heading[0] = heading[1]

    return lats, lons, np.clip(alt, 0, None), np.clip(speed, 0, None), heading


def inject_anomaly(lats, lons, alt, speed, heading, n_points):
    """Injecte une anomalie dans une trajectoire et retourne le type."""
    atype = np.random.choice(["deviation", "altitude_drop", "speed_spike", "gps_jump"])
    climb = int(n_points * 0.2)
    descent = int(n_points * 0.8)
    mid_start = max(climb + 2, n_points // 3)
    mid_end = min(descent - 2, 2 * n_points // 3)

    if atype == "deviation":
        s = np.random.randint(mid_start, mid_end)
        d = min(12, n_points - s)
        lats[s:s+d] += np.random.uniform(0.8, 2.0)
        lons[s:s+d] += np.random.uniform(0.8, 2.0)

    elif atype == "altitude_drop":
        s = np.random.randint(mid_start, mid_end)
        d = min(8, n_points - s)
        alt[s:s+d] -= np.random.uniform(3000, 5000)
        alt = np.clip(alt, 0, None)

    elif atype == "speed_spike":
        s = np.random.randint(mid_start, mid_end)
        d = min(10, n_points - s)
        speed[s:s+d] *= np.random.uniform(2.0, 3.0)

    elif atype == "gps_jump":
        idx = np.random.randint(mid_start, mid_end)
        lats[idx] += np.random.uniform(3, 6)
        lons[idx] += np.random.uniform(3, 6)

    return lats, lons, alt, speed, heading, atype


def generate_dataset(n_normal=40, n_anomaly=10):
    """Génère le dataset complet."""
    np.random.seed(42)
    rows = []

    for i in range(n_normal + n_anomaly):
        is_anomaly = i >= n_normal
        origin = AIRPORTS[np.random.randint(len(AIRPORTS))]
        dest = AIRPORTS[np.random.randint(len(AIRPORTS))]
        while dest == origin:
            dest = AIRPORTS[np.random.randint(len(AIRPORTS))]

        n_pts = np.random.randint(50, 100)
        callsign = f"{'ANOM' if is_anomaly else 'DAV'}{i:03d}"

        lats, lons, alt, speed, heading = make_normal_flight(i, origin, dest, n_pts)

        anomaly_type = "normal"
        if is_anomaly:
            lats, lons, alt, speed, heading, anomaly_type = inject_anomaly(
                lats, lons, alt, speed, heading, n_pts
            )

        for j in range(n_pts):
            rows.append({
                "flight_id": i,
                "callsign": callsign,
                "point": j,
                "latitude": round(lats[j], 5),
                "longitude": round(lons[j], 5),
                "altitude": round(alt[j], 1),
                "speed": round(speed[j], 1),
                "heading": round(heading[j], 1),
                "is_anomaly": is_anomaly,
                "anomaly_type": anomaly_type,
                "origin": origin[0],
                "destination": dest[0],
            })

    df = pd.DataFrame(rows)
    return df


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("Génération des trajectoires de vol...")
    df = generate_dataset(n_normal=40, n_anomaly=10)

    out = os.path.join(DATA_DIR, "flights.csv")
    df.to_csv(out, index=False)

    n_flights = df["flight_id"].nunique()
    n_anom = df[df["is_anomaly"]]["flight_id"].nunique()
    types = df[df["is_anomaly"]]["anomaly_type"].unique().tolist()

    print(f"  {n_flights} vols générés ({n_anom} avec anomalies)")
    print(f"  Types d'anomalies : {types}")
    print(f"  {len(df)} points au total")
    print(f"  Sauvegardé : {out}")


if __name__ == "__main__":
    main()
