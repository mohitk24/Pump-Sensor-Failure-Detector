import json
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import threading
import uvicorn
from backend import app as _fastapi_app
from plotly.subplots import make_subplots

def _start_backend():
    uvicorn.run(_fastapi_app, host="127.0.0.1", port=8000, log_level="warning")

_backend_thread = threading.Thread(target=_start_backend, daemon=True)
_backend_thread.start()

st.set_page_config(page_title = "Pump Failure Detection", page_icon = "🛠️", layout = "wide")

colors = {"NORMAL": "#22c55e", "UNUSUAL": "#f59e0b", "RECOVERING": "#f59e0b", "FAILURE": "#ef4444"}
titles = {
    "NORMAL": "Normal status",
    "UNUSUAL": "Unusual status, check the pump",
    "RECOVERING": "Recovering from a failure",
    "FAILURE": "Failure detected, check the pump immediately",
}

# Enhanced modern UI & card styling
st.markdown("""
<style>
.kpi {
    background: linear-gradient(135deg, #111827 0%, #1f2937 100%);
    border: 1px solid #374151;
    border-radius: 16px;
    padding: 20px;
    text-align: center;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    transition: transform 0.2s ease;
}
.kpi:hover {
    border-color: #4b5563;
    transform: translateY(-2px);
}
.kpi h2 {margin: 0; color: #f9fafb; font-size: 2.2rem; font-weight: 700;}
.kpi p {margin: 6px 0 0; color: #9ca3af; font-size: 0.9rem; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em;}
.banner {
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    margin: 12px 0 20px;
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
}
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0px 0px;
    padding: 10px 20px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html = True)

def banner(alert, score):
    st.markdown(
        f"<div class='banner' style='background:{colors[alert]}'>"
        f"<h1 style='margin:0;color:#fff;font-size:1.8rem;font-weight:800;text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>{titles[alert]}</h1>"
        f"<p style='margin:6px 0 0;color:#fff;font-size:1rem;font-weight:600;'>Anomaly score: {score:.2f}</p></div>",
        unsafe_allow_html = True)

def kpi(col, value, label):
    col.markdown(f"<div class='kpi'><h2>{value}</h2><p>{label}</p></div>", unsafe_allow_html = True)

def runs(mask):
    # Start and end positions of each consecutive True stretch
    m = np.r_[0, np.asarray(mask).astype(int), 0]
    edges = np.flatnonzero(np.diff(m))
    return list(zip(edges[::2], edges[1::2] - 1))

# Sidebar
st.sidebar.title("⚙️ Settings")
api_url = os.getenv("API_URL", "http://localhost:8000")

@st.cache_data(ttl = 30)
def get_health(url):
    r = requests.get(f"{url}/health", timeout = 5)
    r.raise_for_status()
    return r.json()

try:
    info = get_health(api_url)
except Exception:
    st.error("Cannot reach the API. Start it with: `uvicorn backend:app --reload`")
    st.stop()

features = info["features"]
thr = info["anomaly_threshold"]
severe = info["severe_threshold"]
examples = info.get("examples", {})
st.sidebar.success("API connected")
st.sidebar.caption(f"Model uses {len(features)} sensors")
m = info.get("metrics", {})
for k, v in m.items():
    label = k.replace("_", " ").title()
    value = f"{v * 100:.2f}%" if v is not None and v <= 1.0 else (f"{v}" if v is not None else "N/A")
    st.sidebar.markdown(f"**{label}:** {value}")

@st.cache_data(show_spinner = "Running detection...")
def detect(url, rows_json):
    r = requests.post(f"{url}/detect", json = {"rows": json.loads(rows_json)}, timeout = 120)
    r.raise_for_status()
    return pd.DataFrame(r.json())

# Header
st.title("🛠️ Pump Failure Detection")
st.caption("Real-time monitoring for industrial pumps.")

tab_one, tab_csv = st.tabs(["🧪 Check a reading", "📈 Upload a CSV file"])

# Tab 1: type a reading
with tab_one:
    st.markdown("### Sensor Reading Inspection")
    st.write("Type values to sensors to check the pump status.")

    # Start the inputs from the first example (or 0)
    first = next(iter(examples.values()), {})
    for f in features:
        st.session_state.setdefault(f"in_{f}", float(first.get(f, 0.0)))

    def load_example():
        ex = examples.get(st.session_state["example"])
        if ex:
            for f in features:
                st.session_state[f"in_{f}"] = float(ex[f])

    if examples:
        st.selectbox("Load an example", ["Select one"] + list(examples),
                     key = "example", on_change = load_example)

    sensor_labels = {
        "sensor_00": "Motor Casing Vibration (mm/s)",
        "sensor_01": "Motor Frequency A (Hz)",
        "sensor_02": "Motor Frequency B (Hz)",
        "sensor_03": "Motor Frequency C (Hz)",
        "sensor_04": "Motor Speed (RPM)",
        "sensor_05": "Motor Current (Amp)",
        "sensor_06": "Motor Active Power (kW)",
        "sensor_07": "Motor Apparent Power (kVA)",
        "sensor_08": "Motor Reactive Power (kVAR)",
        "sensor_09": "Motor Shaft Power (kW)",
        "sensor_10": "Motor Phase Current A (Amp)",
        "sensor_11": "Motor Phase Current B (Amp)",
        "sensor_12": "Motor Phase Current C (A)",
        "sensor_13": "Motor Coupling Vibration (mm/s)",
        "sensor_14": "Motor Phase Voltage AB (V)",
        "sensor_16": "Motor Phase Voltage BC (V)",
        "sensor_17": "Motor Phase Voltage CA (V)",
        "sensor_18": "Pump Casing Vibration (mm/s)",
        "sensor_19": "Pump Stage 1 Impeller Speed 1 (RPM)",
        "sensor_20": "Pump Stage 1 Impeller Speed 2 (RPM)",
        "sensor_21": "Pump Stage 1 Impeller Speed 3 (RPM)",
        "sensor_22": "Pump Stage 1 Impeller Speed 4 (RPM)",
        "sensor_23": "Pump Stage 1 Impeller Speed 5 (RPM)",
        "sensor_24": "Pump Stage 1 Impeller Speed 6 (RPM)",
        "sensor_25": "Pump Stage 2 Impeller Speed 1 (RPM)",
        "sensor_26": "Pump Stage 2 Impeller Speed 2 (RPM)",
        "sensor_27": "Pump Stage 2 Impeller Speed 3 (RPM)",
        "sensor_28": "Pump Stage 2 Impeller Speed 4 (RPM)",
        "sensor_29": "Pump Stage 2 Impeller Speed 5 (RPM)",
        "sensor_30": "Pump Stage 2 Impeller Speed 6 (RPM)",
        "sensor_31": "Pump Stage 2 Impeller Speed 7 (RPM)",
        "sensor_32": "Pump Stage 2 Impeller Speed 8 (RPM)",
        "sensor_33": "Pump Stage 2 Impeller Speed 9 (RPM)",
        "sensor_34": "Pump Inlet Flow (m³/h)",
        "sensor_35": "Pump Discharge Flow (m³/h)",
        "sensor_36": "Pump Internal Signal",
        "sensor_37": "Pump Lube Oil Overhead Reservoir Level (mm)",
        "sensor_38": "Pump Lube Oil Return Temperature (°C)",
        "sensor_39": "Pump Lube Oil Supply Temperature (°C)",
        "sensor_40": "Pump Thrust Bearing Active Temperature (°C)",
        "sensor_41": "Motor Non-Drive End Radial Bearing Temp 1 (°C)",
        "sensor_42": "Motor Non-Drive End Radial Bearing Temp 2 (°C)",
        "sensor_43": "Pump Thrust Bearing Inactive Temperature (°C)",
        "sensor_44": "Pump Drive End Radial Bearing Temp 1 (°C)",
        "sensor_45": "Pump Non-Drive End Radial Bearing Temp 1 (°C)",
        "sensor_46": "Pump Non-Drive End Radial Bearing Temp 2 (°C)",
        "sensor_47": "Pump Drive End Radial Bearing Temp 2 (°C)",
        "sensor_48": "Pump Inlet Pressure (bar)",
        "sensor_49": "Pump Temp Unknown (°C)",
        "sensor_50": "Pump Discharge Pressure 1 (bar)",
        "sensor_51": "Pump Discharge Pressure 2 (bar)",
    }

    cols3 = st.columns(3)
    vals = {f: cols3[i % 3].number_input(sensor_labels.get(f, f), key=f"in_{f}", format="%.3f") for i, f in enumerate(features)}

    one = detect(api_url, json.dumps([vals])).iloc[0]
    banner(one["alert"], one["anomaly_score"])

    # Say which detector raised the alert
    s = float(one["anomaly_score"])
    p = [one["p_normal"], one["p_recovering"], one["p_broken"]]
    xgb_status = ["NORMAL", "RECOVERING", "BROKEN"][int(np.argmax(p))]

    if one["alert"] == "FAILURE" and xgb_status == "NORMAL":
        st.warning("ML model indicates the pump is in normal condition, but the anomaly detector has raised a failure alert.")
    elif one["alert"] == "FAILURE":
        st.error("The pump is showing signs of failure.")
    elif one["alert"] == "RECOVERING":
        st.info("The pump is recovering from a failure.")
    elif one["alert"] == "UNUSUAL":
        st.warning("The pump is showing unusual behaviour.")
    else:
        st.success("The pump is working in normal condition")

    left, right = st.columns(2)

    # Left: what XGBoost says
    probs = pd.DataFrame({"Status": ["NORMAL", "RECOVERING", "BROKEN"], "Probability": p})
    
    figp = px.bar(probs, x = "Probability", y = "Status", orientation = "h", range_x = [0, 1],
                  title = "Status probabilities", 
                  category_orders={"Status": ["NORMAL", "RECOVERING", "BROKEN"]})
                  
    figp.update_layout(height = 300, template = "plotly_dark", margin = dict(l = 10, r = 10, t = 50, b = 10))
    left.plotly_chart(figp, use_container_width = True)

    # Right: what the anomaly detector says
    axis_max = max(10.0, s * 1.2, severe * 1.2)
    level = "FAILURE" if s > severe else ("UNUSUAL" if s > thr else "NORMAL")

    figg = go.Figure(go.Indicator(
        mode = "gauge", value = s, title = {"text": "Anomaly score"},
        gauge = {"axis": {"range": [0, axis_max]}, "bar": {"color": "white"},
                 "steps": [{"range": [0, thr], "color": colors["NORMAL"]},
                           {"range": [thr, severe], "color": colors["UNUSUAL"]},
                           {"range": [severe, axis_max], "color": colors["FAILURE"]}]}))

    # Score in the centre of the gauge, coloured by its level
    figg.add_annotation(x = 0.5, y = 0.22, xref = "paper", yref = "paper", text = f"{s:.2f}",
                        showarrow = False, font = dict(size = 54, color = colors[level]))
    figg.update_layout(height = 300, template = "plotly_dark", margin = dict(l = 10, r = 10, t = 50, b = 10))
    right.plotly_chart(figg, use_container_width = True)

    # Colour key with squares
    def key(color, text):
        return (f"<span style='display:inline-block;width:12px;height:12px;border-radius:3px;"
                f"background:{color};margin-right:6px'></span>{text}")

    right.markdown(
        key(colors["NORMAL"], f"Normal (below {thr:.1f})") + " &nbsp;&nbsp; "
        + key(colors["UNUSUAL"], f"Unusual ({thr:.1f} to {severe:.1f})") + " &nbsp;&nbsp; "
        + key(colors["FAILURE"], f"Failure (above {severe:.1f})"),
        unsafe_allow_html = True)

# Tab 2: upload a CSV file
with tab_csv:
    st.markdown("### Batch Diagnostics and Timeline Replay")
    up = st.file_uploader("Upload your file", type = ["csv"], accept_multiple_files = False)
    if up is None:
        st.info("Upload a CSV with the sensor columns to scan it for failures.")
    else:
        data = pd.read_csv(up)
        
        col_slider1, col_slider2 = st.columns(2)
        with col_slider1:
            n_rows = st.slider("Rows to analyse", 500, 20000, 5000, 500)
        with col_slider2:
            start = st.number_input("Start row", 0, max(len(data) - 1, 0), 0, step = 1000)
            
        data = data.iloc[start:start + n_rows].reset_index(drop = True)

        # Keep real labels only if they look right
        if "machine_status" in data:
            data = data.rename(columns = {"machine_status": "actual_status"})
        if "actual_status" in data and not data["actual_status"].isin(["NORMAL", "RECOVERING", "BROKEN"]).all():
            data = data.drop(columns = "actual_status")

        missing = [f for f in features if f not in data.columns]
        if missing:
            st.warning(f"Missing sensors filled with typical values: {missing}")

        rows_json = data.reindex(columns = features).to_json(orient = "records")
        res = pd.concat([data, detect(api_url, rows_json)], axis = 1)
        alert = res["alert"].to_numpy()
        x = np.arange(len(res))
        hover = res["timestamp"].astype(str) if "timestamp" in res else pd.Series(x).astype(str)

        # Replay slider starts at the first detected failure
        fault = np.flatnonzero(np.isin(alert, ["FAILURE", "RECOVERING"]))
        first_fail = np.flatnonzero(alert == "FAILURE")
        default_pos = int(first_fail[0]) if len(first_fail) else (int(fault[0]) if len(fault) else 0)
        
        st.markdown("---")
        pos = st.slider("Replay: move through the readings", 0, max(len(res) - 1, 1), default_pos,
                        key = f"pos_{len(res)}_{start}")
        banner(alert[pos], res["anomaly_score"].iloc[pos])

        st.markdown("#### Summary Metrics")
        c1, c2, c3, c4 = st.columns(4)
        kpi(c1, f"{len(res):,}", "Readings analysed")
        kpi(c2, f"{(alert == 'FAILURE').sum():,}", "Failure detected")
        kpi(c3, f"{(alert == 'RECOVERING').sum():,}", "Recovering readings")
        kpi(c4, f"{(alert == 'UNUSUAL').sum():,}", "Unusual readings")

        st.markdown("<br>", unsafe_allow_html=True)

        # Timeline: anomaly score on top, fault probability below
        fig = make_subplots(rows = 2, cols = 1, shared_xaxes = True, row_heights = [0.6, 0.4],
                            vertical_spacing = 0.08,
                            subplot_titles = ("Anomaly Score", "Fault Probability (ML model)"))
        fig.add_trace(go.Scattergl(x = x, y = res["anomaly_score"], mode = "lines", name = "Anomaly score",
                                   line = dict(color = "#94a3b8", width = 1), text = hover,
                                   hovertemplate = "%{text}<br>score %{y:.2f}<extra></extra>"), row = 1, col = 1)
        fig.add_hline(y = thr, line_dash = "dash", line_color = "#f59e0b",
                      annotation_text = "alert threshold", row = 1, col = 1)
        failed = alert == "FAILURE"
        fig.add_trace(go.Scattergl(x = x[failed], y = res["anomaly_score"][failed], mode = "markers",
                                   name = "Failure detected",
                                   marker = dict(color = colors["FAILURE"], size = 9, symbol = "x")), row = 1, col = 1)
        if "actual_status" in res:
            real = (res["actual_status"] == "BROKEN").to_numpy()
            fig.add_trace(go.Scattergl(x = x[real], y = res["anomaly_score"][real], mode = "markers",
                                       name = "Actual failure (label)",
                                       marker = dict(color = "white", size = 12, symbol = "diamond-open",
                                                     line = dict(width = 2))), row = 1, col = 1)
        fig.add_trace(go.Scatter(x = x, y = 1 - res["p_normal"], mode = "lines", name = "Fault probability",
                                 fill = "tozeroy", line = dict(color = "#ef4444", width = 1)), row = 2, col = 1)

        # Colour the background where a failure or recovery is detected
        for name in ["FAILURE", "RECOVERING"]:
            for s, e in runs(alert == name):
                fig.add_vrect(x0 = s - 0.5, x1 = e + 0.5, fillcolor = colors[name], opacity = 0.25,
                              line_width = 0, row = "all", col = "all")
        fig.add_vline(x = pos, line_color = "white", line_width = 2, row = "all", col = "all")
        fig.update_xaxes(title_text = "Reading number", row = 2, col = 1)
        fig.update_layout(height = 560, template = "plotly_dark", margin = dict(l = 10, r = 10, t = 40, b = 10),
                          legend = dict(orientation = "h", y = 1.12))
        st.plotly_chart(fig, use_container_width = True)
        st.caption("Red = failure detected, blue = recovering, white line = replay position.")

        # Detected episodes
        st.subheader("Detected fault episodes")
        eps = [{"Episode": i + 1, "First reading": s, "Last reading": e, "Readings": e - s + 1,
                "Started at": str(res["timestamp"].iloc[s]) if "timestamp" in res else "-"}
               for i, (s, e) in enumerate(runs(np.isin(alert, ["FAILURE", "RECOVERING"])))]
        if eps:
            st.dataframe(pd.DataFrame(eps), use_container_width = True)
        else:
            st.write("No fault episodes found.")

        # Real status vs model alert, only if the CSV has labels
        if "actual_status" in res:
            order = ["NORMAL", "RECOVERING", "BROKEN"]
            cols = ["NORMAL", "UNUSUAL", "RECOVERING", "FAILURE"]
            ct = pd.crosstab(res["actual_status"], res["alert"]).reindex(index = order, columns = cols, fill_value = 0)
            pct = ct.div(ct.sum(axis = 1).replace(0, np.nan), axis = 0).mul(100).dropna(how = "all").round(1)
            figh = px.imshow(pct, text_auto = True, color_continuous_scale = "Blues",
                             labels = dict(x = "Model alert", y = "Actual Status", color = "% of rows"))
            figh.update_layout(height = 330, template = "plotly_dark", margin = dict(l = 10, r = 10, t = 20, b = 10))
            st.subheader("Real Status vs Model Alert")
            st.plotly_chart(figh, use_container_width = True)