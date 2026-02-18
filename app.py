"""
FlightGuard AI v2.0 — Dashboard de Détection d'Anomalies sur Trajectoires de Vol
POC Dassault Aviation · Centre d'Essais en Vol d'Istres
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")

# ============================================================
# CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="FlightGuard AI",
    page_icon="🛩️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# STYLES
# ============================================================
st.markdown("""
<style>
/* ── Base ───────────────────────────────────────────────── */
.block-container { padding-top: 0 !important; padding-bottom: 1rem; }
[data-testid="stSidebar"] {
    background: #060c18;
    border-right: 1px solid #1a2535;
}

/* ── Header ─────────────────────────────────────────────── */
.fg-header {
    background: linear-gradient(90deg, #00102a 0%, #001838 60%, #00102a 100%);
    border-bottom: 2px solid #0070cc;
    padding: 18px 28px 14px 28px;
    margin-bottom: 22px;
}
.fg-title {
    color: #e4eaf2;
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin: 0;
    line-height: 1.2;
}
.fg-subtitle {
    color: #6a83a0;
    font-size: 0.82rem;
    margin: 5px 0 0 0;
}
.fg-badge {
    display: inline-block;
    background: #0070cc20;
    border: 1px solid #0070cc60;
    color: #00a8ff;
    font-size: 0.7rem;
    padding: 2px 10px;
    border-radius: 20px;
    margin-left: 10px;
    vertical-align: middle;
    letter-spacing: 0.5px;
}

/* ── Alert banners ──────────────────────────────────────── */
.alert-danger {
    background: linear-gradient(90deg, #2a0610 0%, #190008 100%);
    border-left: 4px solid #e8194b;
    border-radius: 0 8px 8px 0;
    padding: 12px 18px;
    margin-bottom: 18px;
    color: #ffaec5;
    font-size: 0.88rem;
}
.alert-ok {
    background: linear-gradient(90deg, #002a14 0%, #001a0c 100%);
    border-left: 4px solid #00c96e;
    border-radius: 0 8px 8px 0;
    padding: 12px 18px;
    margin-bottom: 18px;
    color: #80ffbe;
    font-size: 0.88rem;
}

/* ── KPI cards ──────────────────────────────────────────── */
.kpi-card {
    background: linear-gradient(145deg, #0d1928 0%, #091220 100%);
    border: 1px solid #1a2535;
    border-radius: 10px;
    padding: 18px 16px 14px 18px;
    position: relative;
    overflow: hidden;
    min-height: 100px;
}
.kpi-card::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 10px 10px 0 0;
}
.kpi-card.blue::after   { background: #00a8ff; }
.kpi-card.red::after    { background: #e8194b; }
.kpi-card.green::after  { background: #00c96e; }
.kpi-card.orange::after { background: #ff8c00; }
.kpi-card.yellow::after { background: #f5c400; }
.kpi-card.purple::after { background: #9b59f5; }

.kpi-icon  { position: absolute; top: 14px; right: 14px; font-size: 1.6rem; opacity: 0.18; }
.kpi-label { color: #6a83a0; font-size: 0.73rem; text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 7px; }
.kpi-value { color: #e4eaf2; font-size: 1.85rem; font-weight: 700; line-height: 1; }
.kpi-sub   { color: #6a83a0; font-size: 0.78rem; margin-top: 5px; }

/* ── Section titles ─────────────────────────────────────── */
.sect-title {
    color: #c8d6e8;
    font-size: 0.88rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    border-bottom: 1px solid #1a2535;
    padding-bottom: 8px;
    margin: 18px 0 14px 0;
}

/* ── Sidebar ─────────────────────────────────────────────── */
.sb-logo {
    font-size: 1.15rem;
    font-weight: 700;
    color: #e4eaf2;
    letter-spacing: 2px;
    padding: 6px 0 4px 0;
}
.sb-logo span { color: #00a8ff; }
.sb-meta {
    font-size: 0.73rem;
    color: #6a83a0;
    border-top: 1px solid #1a2535;
    padding-top: 12px;
    margin-top: 6px;
    line-height: 1.85;
}

/* ── Metrics override ───────────────────────────────────── */
[data-testid="metric-container"] {
    background: #0d1928;
    border: 1px solid #1a2535;
    border-radius: 8px;
    padding: 12px 16px;
}

/* ── Model info strip ───────────────────────────────────── */
.model-strip {
    background: #0d1928;
    border: 1px solid #1a2535;
    border-radius: 8px;
    padding: 14px 20px;
    display: flex;
    gap: 36px;
    margin-bottom: 18px;
    flex-wrap: wrap;
}
.model-strip-item .label {
    color: #6a83a0; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.5px;
}
.model-strip-item .value {
    color: #e4eaf2; font-size: 0.9rem; font-weight: 600; margin-top: 3px;
}
.model-strip-item .value.accent { color: #00a8ff; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING
# ============================================================
@st.cache_data
def load_results():
    return pd.read_csv(os.path.join(DATA_DIR, "flights_results.csv"))


@st.cache_data
def load_points():
    return pd.read_csv(os.path.join(DATA_DIR, "flights_points.csv"))


@st.cache_data
def load_feature_importances():
    path = os.path.join(DATA_DIR, "feature_importances.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data
def load_model_meta():
    path = os.path.join(MODEL_DIR, "model_meta.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def check_data():
    f1 = os.path.join(DATA_DIR, "flights_results.csv")
    f2 = os.path.join(DATA_DIR, "flights_points.csv")
    if not os.path.exists(f1) or not os.path.exists(f2):
        st.error("Données manquantes. Lance d'abord :")
        st.code(
            "python generate_flights.py\npython train_model.py",
            language="bash",
        )
        st.stop()


# ============================================================
# HELPERS
# ============================================================
def apply_threshold(results, threshold):
    r = results.copy()
    r["predicted_anomaly"] = (r["anomaly_score"] >= threshold).astype(int)
    return r


def compute_metrics(r):
    real = r["is_anomaly"].astype(int)
    pred = r["predicted_anomaly"]
    tp = int(((pred == 1) & (real == 1)).sum())
    fp = int(((pred == 1) & (real == 0)).sum())
    fn = int(((pred == 0) & (real == 1)).sum())
    tn = int(((pred == 0) & (real == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0)
    accuracy  = (tp + tn) / len(r)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=precision, recall=recall, f1=f1, accuracy=accuracy)


def flight_status(predicted, is_real):
    if predicted and is_real:
        return "Vrai positif",   "#e8194b"
    if predicted and not is_real:
        return "Faux positif",   "#ff8c00"
    if not predicted and is_real:
        return "Anomalie manquée", "#f5c400"
    return "Normal", "#00c96e"


ANOMALY_COLORS = {
    "deviation":      "#00a8ff",
    "altitude_drop":  "#e8194b",
    "speed_spike":    "#ff8c00",
    "gps_jump":       "#f5c400",
    "engine_failure": "#9b59f5",
    "nav_error":      "#00c96e",
    "normal":         "#3a4f6a",
}

CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(9,18,32,0.5)",
    margin=dict(t=36, b=24, l=16, r=16),
    font=dict(color="#c8d6e8", size=11),
    xaxis=dict(gridcolor="#1a2535", linecolor="#1a2535"),
    yaxis=dict(gridcolor="#1a2535", linecolor="#1a2535"),
)


# ============================================================
# PAGE 1 — TABLEAU DE BORD
# ============================================================
def page_dashboard(results, threshold):
    results = apply_threshold(results, threshold)
    m = compute_metrics(results)

    n_total    = len(results)
    n_real     = int(results["is_anomaly"].sum())
    n_detected = int(results["predicted_anomaly"].sum())
    det_rate   = m["tp"] / n_real if n_real > 0 else 0
    score_max  = results["anomaly_score"].max()
    score_mean = results["anomaly_score"].mean()

    # --- Alert banner ---
    if n_detected > 0:
        top = (results[results["predicted_anomaly"] == 1]
               .sort_values("anomaly_score", ascending=False)["callsign"]
               .head(6).tolist())
        st.markdown(
            f'<div class="alert-danger">'
            f'⚠️ <strong>{n_detected} vol(s) en alerte</strong> &nbsp;·&nbsp; '
            f'Score max : <strong>{score_max:.4f}</strong> &nbsp;·&nbsp; '
            f'{" &nbsp;·&nbsp; ".join(top)}'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="alert-ok">✅ Aucune anomalie détectée avec le seuil actuel</div>',
            unsafe_allow_html=True,
        )

    # --- KPI cards ---
    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        (c1, "blue",   "✈️",  "Vols analysés",     str(n_total),
         f"{n_real} avec anomalie réelle"),
        (c2, "red",    "🚨",  "Alertes actives",   str(n_detected),
         f"Seuil : {threshold:.4f}"),
        (c3, "green",  "✅",  "Vrais positifs",    str(m["tp"]),
         f"Taux détection : {det_rate:.0%}"),
        (c4, "orange", "⚠️",  "Faux positifs",     str(m["fp"]),
         f"Précision : {m['precision']:.0%}"),
        (c5, "yellow", "📈", "Score moyen",       f"{score_mean:.4f}",
         f"Max : {score_max:.4f}"),
    ]
    for col, color, icon, label, value, sub in cards:
        col.markdown(
            f'<div class="kpi-card {color}">'
            f'<div class="kpi-icon">{icon}</div>'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-sub">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Charts row ---
    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.markdown('<div class="sect-title">Répartition des anomalies</div>',
                    unsafe_allow_html=True)
        anom_df = (results[results["is_anomaly"]]["anomaly_type"]
                   .value_counts().reset_index())
        anom_df.columns = ["type", "count"]
        fig = px.pie(
            anom_df, values="count", names="type",
            color="type", color_discrete_map=ANOMALY_COLORS,
            hole=0.52,
        )
        fig.update_layout(**{**CHART_LAYOUT, "height": 310,
                             "margin": dict(t=10, b=10, l=10, r=10),
                             "legend": dict(font=dict(size=10))})
        fig.update_traces(textinfo="percent+label", textfont_size=10)
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown('<div class="sect-title">Top vols par score d\'anomalie</div>',
                    unsafe_allow_html=True)
        top_n = results.sort_values("anomaly_score", ascending=False).head(18).copy()
        top_n["statut"] = top_n.apply(
            lambda r: flight_status(r["predicted_anomaly"] == 1, r["is_anomaly"])[0],
            axis=1,
        )
        status_colors = {
            "Vrai positif":     "#e8194b",
            "Faux positif":     "#ff8c00",
            "Anomalie manquée": "#f5c400",
            "Normal":           "#00c96e",
        }
        fig = px.bar(
            top_n, x="anomaly_score", y="callsign",
            orientation="h", color="statut",
            color_discrete_map=status_colors,
            labels={"anomaly_score": "Score", "callsign": "", "statut": "Statut"},
        )
        fig.add_vline(
            x=threshold, line_dash="dash", line_color="#00a8ff",
            annotation_text=f"Seuil ({threshold:.4f})",
            annotation_font_color="#00a8ff",
            annotation_position="top right",
        )
        fig.update_layout(**{**CHART_LAYOUT, "height": 380,
                             "yaxis": dict(categoryorder="total ascending",
                                           gridcolor="#1a2535"),
                             "legend": dict(orientation="h", yanchor="bottom",
                                            y=1.02, xanchor="right", x=1)})
        st.plotly_chart(fig, use_container_width=True)

    # --- Alerts table ---
    st.markdown('<div class="sect-title">Alertes actives</div>', unsafe_allow_html=True)
    alert_df = (results[results["predicted_anomaly"] == 1]
                .sort_values("anomaly_score", ascending=False).copy())
    if len(alert_df) == 0:
        st.info("Aucune alerte avec le seuil actuel.")
    else:
        cols_show = ["callsign", "anomaly_type", "anomaly_score", "is_anomaly"]
        if "origin" in alert_df.columns:
            alert_df["trajet"] = alert_df["origin"] + " → " + alert_df["destination"]
            cols_show.append("trajet")
        disp = alert_df[cols_show].copy()
        disp.columns = (["Callsign", "Type réel", "Score", "Anomalie réelle"]
                        + (["Trajet"] if "trajet" in cols_show else []))
        disp["Score"] = disp["Score"].round(4)
        disp["Anomalie réelle"] = disp["Anomalie réelle"].map(
            {True: "⚠️ OUI", False: "NON"}
        )
        st.dataframe(disp, use_container_width=True, hide_index=True)


# ============================================================
# PAGE 2 — CARTE DES VOLS
# ============================================================
def page_fleet(results, points, threshold):
    results = apply_threshold(results, threshold)

    # Filters
    cf1, cf2 = st.columns([2, 3])
    with cf1:
        atype_options = ["Tous"] + sorted(results["anomaly_type"].unique().tolist())
        sel_type = st.selectbox("Type d'anomalie", atype_options)
    with cf2:
        show_cats = st.multiselect(
            "Catégories à afficher",
            ["Normal", "Vrai positif", "Faux positif", "Anomalie manquée"],
            default=["Normal", "Vrai positif", "Faux positif", "Anomalie manquée"],
        )

    if sel_type != "Tous":
        results = results[results["anomaly_type"] == sel_type]

    m = compute_metrics(results)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Vols affichés",      len(results))
    c2.metric("Alertes",            int(results["predicted_anomaly"].sum()))
    c3.metric("Vrais positifs",     m["tp"])
    c4.metric("Score moyen",        f"{results['anomaly_score'].mean():.4f}")

    # Map
    fmap = folium.Map(location=[46.5, 3.0], zoom_start=6, tiles="CartoDB dark_matter")

    folium.Marker(
        [43.5224, 4.9239],
        popup="<b>Dassault Aviation — Istres</b><br>Centre d'Essais en Vol",
        icon=folium.Icon(color="blue", icon="plane", prefix="fa"),
    ).add_to(fmap)

    for _, row in results.iterrows():
        fid    = row["flight_id"]
        flight = points[points["flight_id"] == fid].sort_values("point")
        coords = list(zip(flight["latitude"], flight["longitude"]))
        if len(coords) < 2:
            continue

        label, color = flight_status(row["predicted_anomaly"] == 1, row["is_anomaly"])
        if label not in show_cats:
            continue

        is_flagged = row["predicted_anomaly"] == 1
        weight  = 3.0 if is_flagged else 1.5
        opacity = 0.88 if is_flagged else 0.35

        trajet = (f"{row.get('origin','?')} → {row.get('destination','?')}"
                  if "origin" in results.columns else "N/A")
        aircraft = row.get("aircraft_type", "N/A") if "aircraft_type" in results.columns else "N/A"

        popup_html = (
            f'<div style="font-family:monospace;min-width:200px;'
            f'background:#060c18;padding:10px;border-radius:6px;color:#e4eaf2;">'
            f'<b style="color:#00a8ff;font-size:13px;">{row["callsign"]}</b><br>'
            f'<span style="color:#6a83a0;">{trajet} · {aircraft}</span><br>'
            f'<hr style="border-color:#1a2535;margin:5px 0;">'
            f'Score : <b>{row["anomaly_score"]:.4f}</b><br>'
            f'Type : {row["anomaly_type"]}<br>'
            f'<span style="color:{color};">{label}</span>'
            f'</div>'
        )
        folium.PolyLine(
            coords, color=color, weight=weight, opacity=opacity,
            popup=folium.Popup(popup_html, max_width=240),
            tooltip=f'{row["callsign"]} — {label} ({row["anomaly_score"]:.3f})',
        ).add_to(fmap)

        if is_flagged:
            folium.CircleMarker(
                coords[0], radius=4, color=color,
                fill=True, fill_opacity=0.9, tooltip="Départ",
            ).add_to(fmap)

    legend = (
        '<div style="position:fixed;bottom:28px;left:28px;z-index:1000;'
        'background:rgba(6,12,24,0.93);padding:14px 18px;border-radius:9px;'
        'color:#e4eaf2;font-size:12px;line-height:2.1;border:1px solid #1a2535;">'
        '<b style="color:#00a8ff;letter-spacing:1px;">FLIGHTGUARD AI</b><br>'
        '<span style="color:#00c96e;">━━</span> Vol normal<br>'
        '<span style="color:#e8194b;">━━</span> Anomalie détectée<br>'
        '<span style="color:#ff8c00;">━━</span> Fausse alerte<br>'
        '<span style="color:#f5c400;">━━</span> Anomalie manquée'
        '</div>'
    )
    fmap.get_root().html.add_child(folium.Element(legend))
    st_folium(fmap, width=None, height=590, returned_objects=[])


# ============================================================
# PAGE 3 — ANALYSE D'UN VOL
# ============================================================
def page_flight(results, points, threshold):
    results = apply_threshold(results, threshold)

    # Selector
    sorted_r = results.sort_values("anomaly_score", ascending=False)
    options  = [
        (r["flight_id"],
         f'{"🔴" if r["predicted_anomaly"] == 1 else "🟢"} '
         f'{r["callsign"]}  ·  {r["anomaly_score"]:.4f}  ·  {r["anomaly_type"]}')
        for _, r in sorted_r.iterrows()
    ]
    sel_id = st.selectbox(
        "Sélectionner un vol (trié par score décroissant)",
        [o[0] for o in options],
        format_func=lambda fid: next(o[1] for o in options if o[0] == fid),
    )

    row    = results[results["flight_id"] == sel_id].iloc[0]
    flight = points[points["flight_id"] == sel_id].sort_values("point")
    score  = row["anomaly_score"]
    label, status_color = flight_status(
        row["predicted_anomaly"] == 1, row["is_anomaly"]
    )

    # Header metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Callsign",       row["callsign"])
    c2.metric("Score anomalie", f"{score:.4f}")
    c3.metric("Statut IA",      "⚠️ ALERTE" if row["predicted_anomaly"] else "✅ OK")
    c4.metric("Type réel",      row["anomaly_type"])
    ac = row.get("aircraft_type", "N/A") if "aircraft_type" in results.columns else "N/A"
    c5.metric("Aéronef",        ac)

    # Gauge + map
    col_g, col_m = st.columns([1, 2])

    with col_g:
        st.markdown('<div class="sect-title">Niveau de risque</div>',
                    unsafe_allow_html=True)
        s_min = float(results["anomaly_score"].min())
        s_max = float(results["anomaly_score"].max())
        s_avg = float(results["anomaly_score"].mean())
        q70   = float(results["anomaly_score"].quantile(0.70))
        q90   = float(results["anomaly_score"].quantile(0.90))

        fig_g = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(score, 4),
            delta={"reference": s_avg, "valueformat": ".4f"},
            number={"valueformat": ".4f",
                    "font": {"color": status_color, "size": 26}},
            title={"text": f'<span style="color:{status_color};font-size:13px;">'
                           f'{label}</span>'},
            gauge={
                "axis": {"range": [s_min, s_max],
                         "tickfont": {"color": "#6a83a0", "size": 9}},
                "bar": {"color": status_color},
                "bgcolor": "#0d1928",
                "bordercolor": "#1a2535",
                "steps": [
                    {"range": [s_min, q70], "color": "#061218"},
                    {"range": [q70,  q90],  "color": "#1a120a"},
                    {"range": [q90,  s_max], "color": "#1a060e"},
                ],
                "threshold": {
                    "line": {"color": "#00a8ff", "width": 2},
                    "thickness": 0.75,
                    "value": threshold,
                },
            },
        ))
        fig_g.update_layout(
            **{**CHART_LAYOUT, "height": 285, "margin": dict(t=24, b=8, l=16, r=16)},
        )
        st.plotly_chart(fig_g, use_container_width=True)

    with col_m:
        st.markdown('<div class="sect-title">Trajectoire</div>', unsafe_allow_html=True)
        coords = list(zip(flight["latitude"], flight["longitude"]))
        center = [flight["latitude"].mean(), flight["longitude"].mean()]
        mmap   = folium.Map(location=center, zoom_start=7, tiles="CartoDB dark_matter")
        folium.PolyLine(coords, color=status_color, weight=3, opacity=0.92).add_to(mmap)
        dep = row.get("origin", "Départ")       if "origin" in results.columns else "Départ"
        arr = row.get("destination", "Arrivée") if "origin" in results.columns else "Arrivée"
        folium.CircleMarker(coords[0],  radius=6, color="#00a8ff", fill=True,
                            fill_opacity=1, tooltip=f"Départ : {dep}").add_to(mmap)
        folium.CircleMarker(coords[-1], radius=6, color="#ffffff", fill=True,
                            fill_opacity=1, tooltip=f"Arrivée : {arr}").add_to(mmap)
        st_folium(mmap, width=None, height=275, returned_objects=[])

    # Charts
    st.markdown('<div class="sect-title">Paramètres de vol</div>', unsafe_allow_html=True)

    def area_chart(df, x_col, y_col, title, line_color, fill_color):
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df[x_col], y=df[y_col],
            mode="lines",
            line=dict(color=line_color, width=2),
            fill="tozeroy",
            fillcolor=fill_color,
            name=title,
        ))
        fig.update_layout(**{**CHART_LAYOUT, "height": 270,
                             "title": dict(text=title, font=dict(size=12)),
                             "xaxis": dict(title="Waypoint", gridcolor="#1a2535"),
                             "yaxis": dict(gridcolor="#1a2535")})
        return fig

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            area_chart(flight, "point", "altitude",
                       "Altitude (m)", "#00a8ff", "rgba(0,168,255,0.07)"),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            area_chart(flight, "point", "speed",
                       "Vitesse (m/s)", "#ff6347", "rgba(255,99,71,0.07)"),
            use_container_width=True,
        )

    col1, col2 = st.columns(2)
    with col1:
        fig_h = go.Figure()
        fig_h.add_trace(go.Scatter(
            x=flight["point"], y=flight["heading"],
            mode="lines", line=dict(color="#f5c400", width=2), name="Cap",
        ))
        fig_h.update_layout(**{**CHART_LAYOUT, "height": 270,
                                "title": dict(text="Cap (°)", font=dict(size=12)),
                                "yaxis": dict(range=[0, 360], gridcolor="#1a2535"),
                                "xaxis": dict(title="Waypoint", gridcolor="#1a2535")})
        st.plotly_chart(fig_h, use_container_width=True)

    with col2:
        if "abs_d_lat" in flight.columns and "abs_d_lon" in flight.columns:
            fc = flight.copy()
            fc["delta_pos"] = np.sqrt(fc["abs_d_lat"] ** 2 + fc["abs_d_lon"] ** 2)
            spike_thr = fc["delta_pos"].mean() + 3 * fc["delta_pos"].std()
            fig_gps = go.Figure()
            fig_gps.add_trace(go.Scatter(
                x=fc["point"], y=fc["delta_pos"],
                mode="lines", line=dict(color="#c371f5", width=2),
                fill="tozeroy", fillcolor="rgba(195,113,245,0.07)",
                name="Delta GPS",
            ))
            fig_gps.add_hline(
                y=spike_thr, line_dash="dash", line_color="#e8194b",
                annotation_text="Seuil alerte 3σ",
                annotation_font_color="#e8194b",
                annotation_position="top right",
            )
            fig_gps.update_layout(
                **{**CHART_LAYOUT, "height": 270,
                   "title": dict(text="Variation Position GPS", font=dict(size=12)),
                   "xaxis": dict(title="Waypoint", gridcolor="#1a2535"),
                   "yaxis": dict(gridcolor="#1a2535")}
            )
            st.plotly_chart(fig_gps, use_container_width=True)


# ============================================================
# PAGE 4 — PERFORMANCE DU MODÈLE
# ============================================================
def page_performance(results, threshold):
    results_raw = results.copy()
    results     = apply_threshold(results, threshold)
    m           = compute_metrics(results)
    meta        = load_model_meta()
    feat_imp    = load_feature_importances()

    # Model strip
    if meta:
        trained_at = meta.get("trained_at", "N/A")
        if "T" in str(trained_at):
            trained_at = trained_at.split("T")[0]
        st.markdown(
            f'<div class="model-strip">'
            f'<div class="model-strip-item"><div class="label">Version</div>'
            f'<div class="value accent">v{meta.get("version","N/A")}</div></div>'
            f'<div class="model-strip-item"><div class="label">Modèle</div>'
            f'<div class="value">Isolation Forest · {meta.get("n_estimators",200)} arbres</div></div>'
            f'<div class="model-strip-item"><div class="label">Entraîné le</div>'
            f'<div class="value">{trained_at}</div></div>'
            f'<div class="model-strip-item"><div class="label">Vols</div>'
            f'<div class="value">{meta.get("n_flights","?")} ({meta.get("n_anomalies","?")} anomalies)</div></div>'
            f'<div class="model-strip-item"><div class="label">Features</div>'
            f'<div class="value">{meta.get("n_features","?")} variables</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Précision",  f"{m['precision']:.1%}",
              help="TP / (TP + FP) — Fiabilité des alertes")
    c2.metric("Rappel",     f"{m['recall']:.1%}",
              help="TP / (TP + FN) — Taux de détection")
    c3.metric("F1-Score",   f"{m['f1']:.1%}",
              help="Moyenne harmonique précision/rappel")
    c4.metric("Accuracy",   f"{m['accuracy']:.1%}",
              help="(TP + TN) / Total")

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="sect-title">Matrice de confusion</div>',
                    unsafe_allow_html=True)
        conf = pd.DataFrame(
            [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
            index=["Réel : Normal", "Réel : Anomalie"],
            columns=["Prédit : Normal", "Prédit : Anomalie"],
        )
        fig_cm = px.imshow(
            conf, text_auto=True, aspect="auto",
            color_continuous_scale=[[0, "#060c18"], [0.4, "#003355"],
                                    [1, "#e8194b"]],
        )
        fig_cm.update_layout(**{**CHART_LAYOUT, "height": 300,
                                "coloraxis_showscale": False})
        fig_cm.update_traces(textfont_size=22)
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        st.markdown('<div class="sect-title">Distribution des scores</div>',
                    unsafe_allow_html=True)
        fig_hist = go.Figure()
        for is_a, label, color in [
            (False, "Normal",   "#00c96e"),
            (True,  "Anomalie", "#e8194b"),
        ]:
            sub = results_raw[results_raw["is_anomaly"] == is_a]["anomaly_score"]
            fig_hist.add_trace(go.Histogram(
                x=sub, name=label, nbinsx=22,
                marker_color=color, opacity=0.65,
            ))
        fig_hist.add_vline(
            x=threshold, line_dash="dash", line_color="#00a8ff",
            annotation_text=f"Seuil ({threshold:.4f})",
            annotation_font_color="#00a8ff",
            annotation_position="top right",
        )
        fig_hist.update_layout(
            **{**CHART_LAYOUT, "height": 300, "barmode": "overlay",
               "legend": dict(orientation="h"),
               "xaxis_title": "Score d'anomalie",
               "yaxis_title": "Nombre de vols"}
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # Feature importance
    if feat_imp is not None:
        st.markdown(
            '<div class="sect-title">Importance des features'
            ' <span style="font-weight:400;color:#6a83a0;">'
            '(Random Forest auxiliaire supervisé)</span></div>',
            unsafe_allow_html=True,
        )
        fig_fi = px.bar(
            feat_imp.sort_values("importance"),
            x="importance", y="feature", orientation="h",
            color="importance",
            color_continuous_scale=[[0, "#1a2535"], [0.5, "#005599"],
                                    [1, "#00a8ff"]],
            labels={"importance": "Score d'importance", "feature": ""},
        )
        fig_fi.update_layout(**{**CHART_LAYOUT, "height": 440,
                                "coloraxis_showscale": False})
        st.plotly_chart(fig_fi, use_container_width=True)

    # Sensitivity analysis
    st.markdown(
        '<div class="sect-title">Analyse de sensibilité au seuil</div>',
        unsafe_allow_html=True,
    )
    thresholds = np.linspace(
        results_raw["anomaly_score"].min(),
        results_raw["anomaly_score"].max(),
        60,
    )
    precs, recs, f1s = [], [], []
    for t in thresholds:
        mt = compute_metrics(apply_threshold(results_raw, t))
        precs.append(mt["precision"])
        recs.append(mt["recall"])
        f1s.append(mt["f1"])

    fig_sens = go.Figure()
    for y_data, name, color in [
        (precs, "Précision", "#00a8ff"),
        (recs,  "Rappel",    "#e8194b"),
        (f1s,   "F1-Score",  "#00c96e"),
    ]:
        fig_sens.add_trace(go.Scatter(
            x=thresholds, y=y_data, name=name,
            line=dict(color=color, width=2),
        ))
    fig_sens.add_vline(
        x=threshold, line_dash="dash", line_color="#f5c400",
        annotation_text="Seuil actuel",
        annotation_font_color="#f5c400",
    )
    fig_sens.update_layout(
        **{**CHART_LAYOUT, "height": 310,
           "yaxis": dict(range=[0, 1.05], gridcolor="#1a2535", title="Score"),
           "xaxis": dict(gridcolor="#1a2535", title="Seuil de détection"),
           "legend": dict(orientation="h")}
    )
    st.plotly_chart(fig_sens, use_container_width=True)

    # Detail table + export
    st.markdown('<div class="sect-title">Détail des classifications</div>',
                unsafe_allow_html=True)
    disp = results[["callsign", "anomaly_type", "anomaly_score",
                    "predicted_anomaly", "is_anomaly"]].copy()
    disp.columns = ["Callsign", "Type réel", "Score", "Détecté", "Anomalie réelle"]
    disp["Détecté"]         = disp["Détecté"].map({1: "🔴 OUI", 0: "🟢 NON"})
    disp["Anomalie réelle"] = disp["Anomalie réelle"].map({True: "⚠️ OUI", False: "✅ NON"})
    disp["Score"]           = disp["Score"].round(4)
    disp = disp.sort_values("Score", ascending=False)

    st.download_button(
        "⬇️ Exporter les résultats (CSV)",
        disp.to_csv(index=False).encode("utf-8"),
        "flightguard_results.csv",
        "text/csv",
    )
    st.dataframe(disp, use_container_width=True, hide_index=True)


# ============================================================
# MAIN
# ============================================================
def main():
    check_data()
    results  = load_results()
    points   = load_points()
    meta     = load_model_meta()

    # Enrich results
    if "origin" not in results.columns:
        extra = points.groupby("flight_id").first()[["origin", "destination"]].reset_index()
        results = results.merge(extra, on="flight_id", how="left")
    if "aircraft_type" not in results.columns and "aircraft_type" in points.columns:
        at = points.groupby("flight_id").first()[["aircraft_type"]].reset_index()
        results = results.merge(at, on="flight_id", how="left")

    version = meta.get("version", "1.0")

    # Header
    st.markdown(
        f'<div class="fg-header">'
        f'<p class="fg-title">🛩️ FlightGuard AI'
        f'  <span class="fg-badge">v{version}</span></p>'
        f'<p class="fg-subtitle">'
        f'Détection d\'anomalies sur trajectoires de vol &nbsp;·&nbsp; '
        f'POC Dassault Aviation — Centre d\'Essais d\'Istres</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.markdown(
            '<div class="sb-logo">FLIGHT<span>GUARD</span> AI</div>',
            unsafe_allow_html=True,
        )
        st.markdown("---")

        page = st.radio(
            "Navigation",
            ["🏠 Tableau de Bord",
             "🗺️ Carte des Vols",
             "🔍 Analyse d'un Vol",
             "📊 Performance Modèle"],
        )

        st.markdown("---")
        st.markdown("**Seuil de détection**")

        s_min = float(results["anomaly_score"].min())
        s_max = float(results["anomaly_score"].max())
        s_def = float(results["anomaly_score"].quantile(0.85))
        step  = (s_max - s_min) / 200

        threshold = st.slider(
            "Score d'anomalie",
            min_value=s_min, max_value=s_max,
            value=s_def, step=step,
            format="%.4f",
            help="Ajuste la sensibilité. Plus bas = plus sensible.",
        )
        n_live = int((results["anomaly_score"] >= threshold).sum())
        pct    = n_live / len(results) * 100
        st.caption(f"{n_live} vol(s) signalé(s) · {pct:.1f}% de la flotte")

        if meta:
            trained_at = meta.get("trained_at", "")
            if "T" in trained_at:
                trained_at = trained_at.split("T")[0]
            prec_pct = f"{meta.get('precision', 0):.0%}"
            rec_pct  = f"{meta.get('recall',    0):.0%}"
            f1_pct   = f"{meta.get('f1',        0):.0%}"
            st.markdown(
                f'<div class="sb-meta">'
                f'<b>Modèle</b><br>'
                f'IsolationForest · {meta.get("n_estimators", 200)} arbres<br>'
                f'Entraîné le {trained_at}<br>'
                f'{meta.get("n_flights","?")} vols · {meta.get("n_features","?")} features<br>'
                f'Précision {prec_pct} · Rappel {rec_pct} · F1 {f1_pct}'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="sb-meta">FlightGuard AI · v2.0<br>'
            'POC Dassault Aviation<br>Centre d\'Essais — Istres</div>',
            unsafe_allow_html=True,
        )

    # Routing
    if page == "🏠 Tableau de Bord":
        page_dashboard(results, threshold)
    elif page == "🗺️ Carte des Vols":
        page_fleet(results, points, threshold)
    elif page == "🔍 Analyse d'un Vol":
        page_flight(results, points, threshold)
    elif page == "📊 Performance Modèle":
        page_performance(results, threshold)


if __name__ == "__main__":
    main()
