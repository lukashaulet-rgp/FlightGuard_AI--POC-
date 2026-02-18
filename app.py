"""
FlightGuard AI - Dashboard de Détection d'Anomalies sur Trajectoires de Vol
POC pour Dassault Aviation - Centre d'Essais en Vol d'Istres
"""

import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# --- Config page ---
st.set_page_config(
    page_title="FlightGuard AI",
    page_icon="🛩️",
    layout="wide",
)

# --- Style ---
st.markdown("""
<style>
    .block-container { padding-top: 1rem; }
    .stMetric { background: #0e1117; border: 1px solid #262730; border-radius: 8px; padding: 12px; }
</style>
""", unsafe_allow_html=True)


# --- Chargement données ---
@st.cache_data
def load_results():
    return pd.read_csv(os.path.join(DATA_DIR, "flights_results.csv"))


@st.cache_data
def load_points():
    return pd.read_csv(os.path.join(DATA_DIR, "flights_points.csv"))


def check_data():
    f1 = os.path.join(DATA_DIR, "flights_results.csv")
    f2 = os.path.join(DATA_DIR, "flights_points.csv")
    if not os.path.exists(f1) or not os.path.exists(f2):
        st.error("Données manquantes. Lance d'abord :")
        st.code("python generate_flights.py\npython train_model.py", language="bash")
        st.stop()


# ============================
# PAGE : VUE FLOTTE
# ============================
def page_fleet(results, points):
    st.header("🗺️ Vue Flotte - Carte des Trajectoires")

    # --- KPIs ---
    n_total = len(results)
    n_detected = results["predicted_anomaly"].sum()
    n_real = results["is_anomaly"].sum()
    tp = ((results["predicted_anomaly"] == 1) & (results["is_anomaly"])).sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Vols analysés", n_total)
    c2.metric("Anomalies détectées", n_detected)
    c3.metric("Vrais positifs", tp)
    c4.metric("Score moyen", f"{results['anomaly_score'].mean():.2f}")

    # --- Carte ---
    m = folium.Map(location=[46.5, 3.0], zoom_start=6, tiles="CartoDB dark_matter")

    # Marqueur Istres
    folium.Marker(
        [43.5224, 4.9239],
        popup="<b>Dassault Aviation - Istres</b><br>Centre d'Essais en Vol",
        icon=folium.Icon(color="blue", icon="plane", prefix="fa"),
    ).add_to(m)

    for _, row in results.iterrows():
        fid = row["flight_id"]
        flight = points[points["flight_id"] == fid].sort_values("point")
        coords = list(zip(flight["latitude"], flight["longitude"]))

        if len(coords) < 2:
            continue

        is_detected = row["predicted_anomaly"] == 1
        is_real = row["is_anomaly"]

        if is_detected and is_real:
            color, label = "red", "Anomalie détectée"
        elif is_detected and not is_real:
            color, label = "orange", "Fausse alerte"
        elif not is_detected and is_real:
            color, label = "yellow", "Anomalie manquée"
        else:
            color, label = "#00cc66", "Normal"

        folium.PolyLine(
            coords,
            color=color,
            weight=2.5 if is_detected else 1.5,
            opacity=0.8 if is_detected else 0.4,
            popup=f"<b>{row['callsign']}</b><br>{label}<br>Score: {row['anomaly_score']:.2f}<br>Type: {row['anomaly_type']}",
            tooltip=row["callsign"],
        ).add_to(m)

    # Légende
    legend = """
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;background:rgba(0,0,0,0.85);
    padding:14px;border-radius:10px;color:white;font-size:13px;line-height:1.8;">
    <b>FlightGuard AI</b><br>
    <span style="color:#00cc66">━━</span> Vol normal<br>
    <span style="color:red">━━</span> Anomalie détectée<br>
    <span style="color:orange">━━</span> Fausse alerte<br>
    <span style="color:yellow">━━</span> Anomalie manquée
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend))

    st_folium(m, width=None, height=550, returned_objects=[])


# ============================
# PAGE : ANALYSE D'UN VOL
# ============================
def page_flight(results, points):
    st.header("🔍 Analyse Détaillée d'un Vol")

    # Sélection du vol
    flight_options = []
    for _, r in results.iterrows():
        flag = "🔴" if r["predicted_anomaly"] == 1 else "🟢"
        flight_options.append((r["flight_id"], f"{flag} {r['callsign']} — score: {r['anomaly_score']:.2f}"))

    flight_options.sort(key=lambda x: -results[results["flight_id"] == x[0]]["anomaly_score"].values[0])
    selected_id = st.selectbox(
        "Sélectionner un vol",
        options=[x[0] for x in flight_options],
        format_func=lambda fid: [x[1] for x in flight_options if x[0] == fid][0],
    )

    row = results[results["flight_id"] == selected_id].iloc[0]
    flight = points[points["flight_id"] == selected_id].sort_values("point")

    # KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Callsign", row["callsign"])
    c2.metric("Score anomalie", f"{row['anomaly_score']:.2f}")
    status = "🔴 ANOMALIE" if row["predicted_anomaly"] == 1 else "🟢 NORMAL"
    c3.metric("Détection IA", status)
    c4.metric("Réalité", row["anomaly_type"])
    c5.metric("Trajet", f"{row.get('origin', '?')} → {row.get('destination', '?')}" if "origin" in results.columns else "N/A")

    # Mini carte
    coords = list(zip(flight["latitude"], flight["longitude"]))
    center = [flight["latitude"].mean(), flight["longitude"].mean()]
    m = folium.Map(location=center, zoom_start=7, tiles="CartoDB dark_matter")
    color = "red" if row["predicted_anomaly"] == 1 else "#00cc66"
    folium.PolyLine(coords, color=color, weight=3, opacity=0.9).add_to(m)
    folium.CircleMarker(coords[0], radius=5, color="white", fill=True, tooltip="Départ").add_to(m)
    folium.CircleMarker(coords[-1], radius=5, color="cyan", fill=True, tooltip="Arrivée").add_to(m)
    st_folium(m, width=None, height=350, returned_objects=[])

    # Graphiques
    st.subheader("Paramètres de vol")
    col1, col2 = st.columns(2)

    with col1:
        fig = px.line(flight, x="point", y="altitude", title="Altitude (m)")
        fig.update_traces(line_color="#00bfff")
        fig.update_layout(height=300, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.line(flight, x="point", y="speed", title="Vitesse (m/s)")
        fig.update_traces(line_color="#ff6347")
        fig.update_layout(height=300, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.line(flight, x="point", y="heading", title="Cap (°)")
        fig.update_traces(line_color="#ffd700")
        fig.update_layout(height=300, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "abs_d_lat" in flight.columns and "abs_d_lon" in flight.columns:
            flight_copy = flight.copy()
            flight_copy["delta_position"] = np.sqrt(flight_copy["abs_d_lat"]**2 + flight_copy["abs_d_lon"]**2)
            fig = px.line(flight_copy, x="point", y="delta_position", title="Variation de position (saut GPS)")
            fig.update_traces(line_color="#ff69b4")
            fig.update_layout(height=300, template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)


# ============================
# PAGE : PERFORMANCE DU MODÈLE
# ============================
def page_performance(results):
    st.header("📊 Performance du Modèle")

    real = results["is_anomaly"].astype(int)
    pred = results["predicted_anomaly"]

    tp = ((pred == 1) & (real == 1)).sum()
    fp = ((pred == 1) & (real == 0)).sum()
    fn = ((pred == 0) & (real == 1)).sum()
    tn = ((pred == 0) & (real == 0)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / len(results)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", f"{precision:.0%}")
    c2.metric("Recall", f"{recall:.0%}")
    c3.metric("F1-Score", f"{f1:.0%}")
    c4.metric("Accuracy", f"{accuracy:.0%}")

    col1, col2 = st.columns(2)

    with col1:
        # Matrice de confusion
        conf = pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["Réel: Normal", "Réel: Anomal"],
            columns=["Prédit: Normal", "Prédit: Anomal"],
        )
        fig = px.imshow(
            conf, text_auto=True, color_continuous_scale="Blues",
            title="Matrice de Confusion"
        )
        fig.update_layout(height=400, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Distribution des scores
        fig = px.histogram(
            results, x="anomaly_score", color="is_anomaly",
            nbins=25, barmode="overlay", opacity=0.7,
            color_discrete_map={True: "red", False: "#00cc66"},
            labels={"is_anomaly": "Anomalie réelle", "anomaly_score": "Score"},
            title="Distribution des Scores d'Anomalie"
        )
        fig.update_layout(height=400, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    # Tableau des détections
    st.subheader("Détail des détections")
    display_df = results[["callsign", "anomaly_type", "anomaly_score", "predicted_anomaly", "is_anomaly"]].copy()
    display_df.columns = ["Callsign", "Type réel", "Score", "Détecté", "Anomalie réelle"]
    display_df["Détecté"] = display_df["Détecté"].map({1: "🔴 OUI", 0: "🟢 NON"})
    display_df["Anomalie réelle"] = display_df["Anomalie réelle"].map({True: "OUI", False: "NON"})
    display_df = display_df.sort_values("Score", ascending=False)
    st.dataframe(display_df, use_container_width=True, hide_index=True)


# ============================
# MAIN
# ============================
def main():
    st.title("🛩️ FlightGuard AI")
    st.caption("Détection d'anomalies sur trajectoires de vol — POC Dassault Aviation Istres")

    check_data()
    results = load_results()
    points = load_points()

    # Ajout infos origin/dest depuis points
    if "origin" not in results.columns:
        origins = points.groupby("flight_id").first()[["origin", "destination"]].reset_index()
        results = results.merge(origins, on="flight_id", how="left")

    page = st.sidebar.radio("Navigation", ["Carte des Vols", "Analyse d'un Vol", "Performance Modèle"])

    if page == "Carte des Vols":
        page_fleet(results, points)
    elif page == "Analyse d'un Vol":
        page_flight(results, points)
    elif page == "Performance Modèle":
        page_performance(results)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**FlightGuard AI** v1.0")
    st.sidebar.markdown("POC Dassault Aviation")
    st.sidebar.markdown("Centre d'Essais - Istres")


if __name__ == "__main__":
    main()
