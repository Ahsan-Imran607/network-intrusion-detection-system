
from pathlib import Path
from datetime import datetime
import sqlite3
import json
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import plotly.express as px

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import NetGuardMLP
from src.model_multiclass import NetGuardMulticlass
from src.input_validation import clean_uploaded_frame


# ============================================================
# NETGUARD AI - STREAMLIT APPLICATION
# Run: py -m streamlit run app.py
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
DB_PATH = ROOT / "data" / "netguard_history.db"

PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
BINARY_MODEL_PATH = MODEL_DIR / "netguard_model.pth"
MULTICLASS_MODEL_PATH = MODEL_DIR / "netguard_multiclass_model.pth"

BINARY_REPORT_PATH = REPORT_DIR / "evaluation_report.txt"
MULTICLASS_REPORT_PATH = REPORT_DIR / "multiclass_evaluation_report.txt"
BINARY_HISTORY_PATH = REPORT_DIR / "training_history.csv"
MULTICLASS_HISTORY_PATH = REPORT_DIR / "multiclass_training_history.csv"

CLASS_NAMES = [
    "Normal", "DDoS", "DoS", "Port Scan",
    "Brute Force", "Web Attack", "Botnet", "Other"
]

DEVICE = torch.device("cpu")

st.set_page_config(
    page_title="NetGuard AI | Network Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# THEME
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #080f1d;
    --panel: #101b2d;
    --panel2: #142239;
    --line: #233650;
    --text: #edf4ff;
    --muted: #8ea2bd;
    --blue: #4da3ff;
    --cyan: #38c6d9;
    --orange: #ff9b54;
    --red: #ff647c;
    --green: #35c995;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: radial-gradient(
        ellipse at 20% 0%,
        #132846 0%,
        #080f1d 48%
    );
    color: var(--text);
}

[data-testid="stSidebar"] {
    background: #0b1525;
    border-right: 1px solid #1e3049;
}

[data-testid="stSidebar"] * {
    color: #dce8f8;
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #f2f7ff !important;
}

h1 {
    letter-spacing: -1.2px;
}

p, label, .stMarkdown {
    color: #d4e0f0;
}

.small-muted {
    color: #91a6c1;
    font-size: 0.88rem;
}

.eyebrow {
    color: #65b5ff;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: .72rem;
    font-weight: 700;
}

.hero {
    background: linear-gradient(
        115deg,
        rgba(25,54,88,.92),
        rgba(15,29,49,.92)
    );
    border: 1px solid #294767;
    border-radius: 18px;
    padding: 26px 30px;
    margin-bottom: 22px;
}

.hero-title {
    font-family: 'Space Grotesk';
    font-size: 2.1rem;
    font-weight: 700;
    color: #f4f8ff;
    margin: 4px 0;
}

.hero-sub {
    color: #a9bdd6;
    font-size: 1rem;
}

.metric-card {
    background: linear-gradient(145deg,#14243a,#0f1a2c);
    border: 1px solid #263d5b;
    border-radius: 15px;
    padding: 17px 19px;
    min-height: 112px;
}

.metric-label {
    color: #94a9c4;
    font-size: .82rem;
    font-weight: 600;
}

.metric-value {
    color: #f1f6ff;
    font-family: 'Space Grotesk';
    font-size: 1.8rem;
    font-weight: 700;
    margin-top: 5px;
}

.metric-note {
    color: #6f8baa;
    font-size: .75rem;
    margin-top: 2px;
}

.section-card {
    background: #101c2e;
    border: 1px solid #223750;
    border-radius: 15px;
    padding: 18px 20px;
}

.pill {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: .74rem;
    font-weight: 700;
    background: #173653;
    color: #7dc5ff;
}

div[data-testid="stMetric"] {
    background: #111f33;
    border: 1px solid #263c58;
    padding: 14px 16px;
    border-radius: 13px;
}

div[data-testid="stMetric"] label {
    color: #91a8c5;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #f4f8ff;
}

.stButton button, .stDownloadButton button {
    border-radius: 9px;
    border: 1px solid #3677b5;
    background: linear-gradient(90deg,#1764a7,#237fba);
    color: white;
    font-weight: 700;
}

.stButton button:hover, .stDownloadButton button:hover {
    border-color: #70bcff;
    color: white;
}

.stTextInput input,
.stSelectbox div[data-baseweb="select"],
.stTextArea textarea {
    background: #101d30;
    color: #edf4ff;
}

hr {
    border-color: #233750;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263b56;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATABASE
# ============================================================

def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        DB_PATH,
        check_same_thread=False
    )

    conn.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            filename TEXT NOT NULL,
            model_type TEXT NOT NULL,
            total_records INTEGER NOT NULL,
            normal_records INTEGER NOT NULL,
            attack_records INTEGER NOT NULL,
            summary_json TEXT NOT NULL,
            results_csv BLOB NOT NULL
        )
    """)

    conn.commit()
    return conn


def save_analysis(filename, model_type, results):
    total = len(results)

    normal = int(
        (results["Prediction"] == "Normal").sum()
    )

    attacks = total - normal

    counts = results["Prediction"].value_counts().to_dict()

    csv_bytes = results.to_csv(
        index=False
    ).encode("utf-8")

    conn = get_connection()

    conn.execute(
        """
        INSERT INTO analyses
        (
            created_at,
            filename,
            model_type,
            total_records,
            normal_records,
            attack_records,
            summary_json,
            results_csv
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().astimezone().isoformat(timespec="seconds"),
            filename,
            model_type,
            total,
            normal,
            attacks,
            json.dumps(counts),
            sqlite3.Binary(csv_bytes)
        )
    )

    conn.commit()
    conn.close()


def load_history():
    conn = get_connection()

    frame = pd.read_sql_query(
        """
        SELECT
            id,
            created_at,
            filename,
            model_type,
            total_records,
            normal_records,
            attack_records,
            summary_json
        FROM analyses
        ORDER BY id DESC
        """,
        conn
    )

    conn.close()
    return frame


def load_saved_csv(analysis_id):
    conn = get_connection()

    row = conn.execute(
        "SELECT results_csv FROM analyses WHERE id=?",
        (int(analysis_id),)
    ).fetchone()

    conn.close()

    return bytes(row[0]) if row else None


def delete_analysis(analysis_id):
    conn = get_connection()

    conn.execute(
        "DELETE FROM analyses WHERE id=?",
        (int(analysis_id),)
    )

    conn.commit()
    conn.close()


# ============================================================
# BACKEND
# ============================================================

@st.cache_resource(
    show_spinner="Loading trained models and preprocessing pipeline..."
)
def load_backend():

    required = [
        PREPROCESSOR_PATH,
        BINARY_MODEL_PATH,
        MULTICLASS_MODEL_PATH
    ]

    missing = [
        str(path.relative_to(ROOT))
        for path in required
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Required backend files are missing: "
            + ", ".join(missing)
        )

    # Load the exact Phase 2 preprocessing pipeline.
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    input_features = len(
        preprocessor.get_feature_names_out()
    )

    expected_raw_features = list(
        preprocessor.feature_names_in_
    )

    # Load binary model.
    binary_model = NetGuardMLP(
        input_features=input_features
    )

    binary_state = torch.load(
        BINARY_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    binary_model.load_state_dict(binary_state)
    binary_model.eval()

    # Load multiclass model.
    multi_checkpoint = torch.load(
        MULTICLASS_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    multiclass_model = NetGuardMulticlass(
        input_features=multi_checkpoint.get(
            "input_features",
            input_features
        ),
        num_classes=multi_checkpoint.get(
            "num_classes",
            8
        )
    )

    multiclass_model.load_state_dict(
        multi_checkpoint["model_state_dict"]
    )

    multiclass_model.eval()

    class_names = multi_checkpoint.get(
        "class_names",
        CLASS_NAMES
    )

    return (
        preprocessor,
        binary_model,
        multiclass_model,
        class_names,
        expected_raw_features,
        input_features
    )


def predict_uploaded_data(uploaded_file, model_choice, backend):

    (
        preprocessor,
        binary_model,
        multiclass_model,
        class_names,
        expected,
        input_size
    ) = backend

    results = []
    record_number = 1
    chunk_size = 10000

    if model_choice not in ("Basic", "Premium"):
        raise ValueError("Invalid prediction mode.")

    try:
        uploaded_file.seek(0)

        reader = pd.read_csv(
            uploaded_file,
            chunksize=chunk_size,
            low_memory=True,
            encoding="utf-8-sig",
            on_bad_lines="error"
        )

        for raw in reader:

            if raw.empty:
                continue

            clean = clean_uploaded_frame(
                raw,
                expected
            )

            transformed = preprocessor.transform(clean)

            transformed = np.asarray(
                transformed,
                dtype=np.float32
            )

            if (
                transformed.ndim != 2
                or transformed.shape[1] != input_size
            ):
                raise ValueError(
                    "Preprocessing produced an unexpected feature shape."
                )

            if not np.isfinite(transformed).all():
                raise ValueError(
                    "Preprocessing produced invalid numerical values. "
                    "Please check the uploaded CSV."
                )

            x = torch.from_numpy(transformed)

            chunk_results = []

            with torch.no_grad():

                batch_size = 2048

                for start in range(0, len(x), batch_size):

                    batch = x[start:start + batch_size]

                    if model_choice == "Basic":

                        logits = binary_model(batch).reshape(-1)

                        scores = torch.sigmoid(
                            logits
                        ).cpu().numpy()

                        for score in scores:

                            is_attack = score >= 0.5

                            chunk_results.append({
                                "Record": record_number,
                                "Prediction": (
                                    "Attack" if is_attack else "Normal"
                                ),
                                "Confidence": float(
                                    score if is_attack else 1 - score
                                ) * 100,
                                "Attack Score": float(score) * 100
                            })

                            record_number += 1

                    else:

                        logits = multiclass_model(batch)

                        probabilities = torch.softmax(
                            logits,
                            dim=1
                        ).cpu().numpy()

                        indices = probabilities.argmax(axis=1)

                        for index, probs in zip(indices, probabilities):

                            index = int(index)

                            chunk_results.append({
                                "Record": record_number,
                                "Prediction": class_names[index],
                                "Confidence": float(probs[index]) * 100,
                                "Attack Score": float(
                                    1 - probs[0]
                                ) * 100
                            })

                            record_number += 1

            results.extend(chunk_results)

            del raw, clean, transformed, x

    except Exception as exc:
        raise ValueError(
            f"CSV processing failed: {exc}"
        ) from exc

    if not results:
        raise ValueError("The uploaded CSV contains no records.")

    return pd.DataFrame(results)



# ============================================================
# UTILITIES
# ============================================================

def metric_card(label, value, note=""):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def read_report_metrics(path):

    if not path.exists():
        return {}

    content = path.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    found = {}

    keys = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "Weighted F1"
    ]

    for key in keys:

        match = re.search(
            rf"^{re.escape(key)}\s*:\s*([0-9.]+)",
            content,
            re.MULTILINE
        )

        if match:
            found[key] = float(match.group(1))

    return found


def load_classification_table(path):

    if not path.exists():
        return None

    content = path.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    lines = content.splitlines()

    start = next(
        (
            i for i, line in enumerate(lines)
            if (
                "precision" in line
                and "recall" in line
                and "f1-score" in line
            )
        ),
        None
    )

    if start is None:
        return None

    records = []

    for line in lines[start + 1:]:

        parts = line.split()

        if (
            len(parts) == 5
            and parts[0] not in (
                "accuracy",
                "macro",
                "weighted"
            )
        ):

            try:
                records.append({
                    "Class": " ".join(parts[:-4]),
                    "Precision": float(parts[-4]),
                    "Recall": float(parts[-3]),
                    "F1-score": float(parts[-2]),
                    "Support": int(parts[-1])
                })

            except ValueError:
                pass

    return (
        pd.DataFrame(records)
        if records
        else None
    )


def page_header(eyebrow, title, subtitle):

    st.markdown(
        f"""
        <div class="eyebrow">{eyebrow}</div>
        <h1 style="margin-top:4px;margin-bottom:2px;">
            {title}
        </h1>
        <div class="small-muted" style="margin-bottom:22px;">
            {subtitle}
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:12px;margin:8px 0 24px 0;">
            <div style="background:linear-gradient(135deg,#2589db,#36c5d6);padding:10px 12px;border-radius:12px;font-size:22px;">
                🛡️
            </div>
            <div>
                <div style="font-family:Space Grotesk;font-size:21px;font-weight:700;color:#f2f7ff;">
                    NetGuard AI
                </div>
                <div style="font-size:11px;color:#829bb9;letter-spacing:1.4px;">
                    NETWORK DEFENSE CENTER
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Prediction Center",
            "Threat Intelligence",
            "Analysis History",
            "Model Performance",
            "Dataset Explorer",
            "Model Information",
            "About"
        ]
    )

    st.markdown("---")

    st.markdown(
        '<span class="pill">● LOCAL INFERENCE</span>',
        unsafe_allow_html=True
    )

    st.caption("Models run locally on this machine.")
    st.caption("No live network monitoring is performed.")


# ============================================================
# LOAD DATA AND BACKEND
# ============================================================

history = load_history()

try:
    backend = load_backend()
    backend_ready = True
    backend_error = None

except Exception as exc:
    backend_ready = False
    backend_error = str(exc)


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">NETWORK SECURITY ANALYTICS</div>
        <div class="hero-title">
            See threats before they spread.
        </div>
        <div class="hero-sub">
            Analyze network-flow records with your trained NetGuard AI models.
        </div>
    </div>
    """, unsafe_allow_html=True)

    total = (
        int(history["total_records"].sum())
        if not history.empty else 0
    )

    normal = (
        int(history["normal_records"].sum())
        if not history.empty else 0
    )

    attacks = (
        int(history["attack_records"].sum())
        if not history.empty else 0
    )

    analyses = len(history)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "RECORDS ANALYZED",
            f"{total:,}",
            "Across saved analyses"
        )

    with c2:
        metric_card(
            "NORMAL RECORDS",
            f"{normal:,}",
            "Predicted as normal"
        )

    with c3:
        metric_card(
            "ATTACK RECORDS",
            f"{attacks:,}",
            "Predicted as malicious"
        )

    with c4:
        metric_card(
            "ANALYSES RUN",
            f"{analyses:,}",
            "Saved locally"
        )

    st.write("")

    left, right = st.columns([1.15, 1])

    with left:

        st.markdown("### Traffic classification")

        if total:

            pie = pd.DataFrame({
                "Traffic": ["Normal", "Attack"],
                "Records": [normal, attacks]
            })

            fig = px.pie(
                pie,
                names="Traffic",
                values="Records",
                hole=.68,
                color="Traffic",
                color_discrete_map={
                    "Normal": "#35c995",
                    "Attack": "#ff647c"
                }
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#dce8f8",
                legend_title_text="",
                margin=dict(t=10, b=10, l=10, r=10),
                annotations=[
                    dict(
                        text=f"{total:,}<br><sup>records</sup>",
                        x=.5,
                        y=.5,
                        font_size=19,
                        showarrow=False,
                        font_color="#edf4ff"
                    )
                ]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info(
                "Your dashboard will populate after the first CSV analysis."
            )

    with right:

        st.markdown("### Recent analysis activity")

        if not history.empty:

            recent = history.head(6)[
                [
                    "created_at",
                    "filename",
                    "model_type",
                    "total_records"
                ]
            ].copy()

            recent.columns = [
                "Time",
                "File",
                "Model",
                "Records"
            ]

            st.dataframe(
                recent,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.markdown("""
            <div class="section-card">
                <div class="small-muted">
                    No analyses yet. Open Prediction Center to upload a network-flow CSV.
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("### Platform status")

    s1, s2, s3 = st.columns(3)

    with s1:
        st.markdown("""
        <div class="section-card">
            <b>Inference engine</b><br>
            <span class="small-muted">PyTorch · CPU execution</span>
        </div>
        """, unsafe_allow_html=True)

    with s2:
        st.markdown("""
        <div class="section-card">
            <b>Preprocessing</b><br>
            <span class="small-muted">Saved Phase 2 pipeline</span>
        </div>
        """, unsafe_allow_html=True)

    with s3:
        st.markdown("""
        <div class="section-card">
            <b>Activity storage</b><br>
            <span class="small-muted">Local SQLite history</span>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# PREDICTION CENTER
# ============================================================

elif page == "Prediction Center":

    page_header(
        "ANALYSIS WORKSPACE",
        "Prediction Center",
        "Upload a CIC-IDS2017-compatible network-flow CSV and run local inference."
    )

    if not backend_ready:

        st.error(
            "The prediction backend could not be loaded."
        )

        st.code(backend_error)

        st.info(
            "Check that the three required files exist inside the project's models/ folder."
        )

    else:

        mode = st.radio(
            "Choose prediction mode",
            ["Basic", "Demo Premium"],
            horizontal=True,
            help=(
                "Basic predicts Normal or Attack. "
                "Demo Premium predicts one of eight grouped categories."
            )
        )

        is_premium = mode == "Demo Premium"

        model_choice = (
            "Premium" if is_premium else "Basic"
        )

        if is_premium:

            st.markdown("""
            <div class="section-card">
                <span class="pill">DEMO PREMIUM</span>
                <h3 style="margin:10px 0 4px 0;">
                    Advanced threat classification
                </h3>
                <div class="small-muted">
                    Identifies Normal, DDoS, DoS, Port Scan, Brute Force,
                    Web Attack, Botnet or Other.
                </div>
                <div style="color:#ffb16f;font-size:.8rem;margin-top:8px;">
                    Demo experience only — no payment is collected or required.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="section-card">
                <span class="pill">BASIC</span>
                <h3 style="margin:10px 0 4px 0;">
                    Binary traffic classification
                </h3>
                <div class="small-muted">
                    Classifies each network flow as Normal or Attack.
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        uploaded = st.file_uploader(
            "Upload network-flow CSV",
            type=["csv"],
            help=(
                "Expected input: CIC-IDS2017 flow feature columns. "
                "Packet capture (.pcap) files are not supported."
            )
        )

        if uploaded is not None:

            st.caption(
                f"Selected file: {uploaded.name} · "
                f"{uploaded.size / 1024:.1f} KB"
            )

            if st.button(
                "Run threat analysis",
                type="primary",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Preprocessing records and running the trained model..."
                    ):

                        result = predict_uploaded_data(
                            uploaded,
                            model_choice,
                            backend
                        )

                    save_analysis(
                        uploaded.name,
                        model_choice,
                        result
                    )

                    st.session_state["latest_result"] = result
                    st.session_state["latest_filename"] = uploaded.name
                    st.session_state["latest_mode"] = model_choice

                    st.success(
                        f"Analysis complete — {len(result):,} records processed."
                    )

                except Exception as exc:
                    st.error(str(exc))

        if "latest_result" in st.session_state:

            result = st.session_state["latest_result"]

            st.markdown("---")
            st.markdown("### Analysis results")

            total = len(result)

            normal_count = int(
                (result["Prediction"] == "Normal").sum()
            )

            attack_count = total - normal_count

            a, b, c = st.columns(3)

            with a:
                metric_card("TOTAL FLOWS", f"{total:,}")

            with b:
                metric_card("NORMAL", f"{normal_count:,}")

            with c:
                metric_card(
                    "ATTACK / NON-NORMAL",
                    f"{attack_count:,}"
                )

            dist = (
                result["Prediction"]
                .value_counts()
                .rename_axis("Prediction")
                .reset_index(name="Records")
            )

            chart = px.bar(
                dist,
                x="Prediction",
                y="Records",
                color="Prediction",
                color_discrete_sequence=[
                    "#4da3ff",
                    "#ff9b54",
                    "#ff647c",
                    "#38c6d9",
                    "#a78bfa"
                ]
            )

            chart.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#dce8f8",
                showlegend=False,
                margin=dict(t=15, b=10)
            )

            st.plotly_chart(
                chart,
                use_container_width=True
            )

            st.markdown("#### Prediction records")

            st.caption(
                f"Analyzed file: {st.session_state.get('latest_filename', 'Unknown')} "
                f"| Model: {st.session_state.get('latest_mode', 'Unknown')}"
            )

            f1, f2 = st.columns(2)

            with f1:
                filter_value = st.selectbox(
                    "Filter predictions",
                    ["All"] + sorted(
                        result["Prediction"].unique().tolist()
                    )
                )

            with f2:
                confidence_range = st.slider(
                    "Confidence range (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=(0.0, 100.0),
                    step=1.0
                )

            shown = result.copy()

            if filter_value != "All":
                shown = shown[
                    shown["Prediction"] == filter_value
                ]

            shown = shown[
                shown["Confidence"].between(
                    confidence_range[0],
                    confidence_range[1]
                )
            ]

            sort_by = st.selectbox(
                "Sort records",
                [
                    "Original order",
                    "Highest confidence",
                    "Highest attack score"
                ]
            )

            if sort_by == "Highest confidence":
                shown = shown.sort_values(
                    "Confidence",
                    ascending=False,
                    kind="stable"
                )

            elif sort_by == "Highest attack score":
                shown = shown.sort_values(
                    "Attack Score",
                    ascending=False,
                    kind="stable"
                )

            st.caption(
                f"Showing {len(shown):,} of {len(result):,} records."
            )

            if shown.empty:
                st.info("No records match the selected filters.")

            st.dataframe(
                shown,
                use_container_width=True,
                hide_index=True,
                height=380
            )

            export_all, export_filtered = st.columns(2)

            with export_all:
                st.download_button(
                    "Download all results (CSV)",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="netguard_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            with export_filtered:
                st.download_button(
                    "Download filtered results (CSV)",
                    data=shown.to_csv(index=False).encode("utf-8"),
                    file_name="netguard_filtered_predictions.csv",
                    mime="text/csv",
                    disabled=shown.empty,
                    use_container_width=True
                )

            st.caption(
                "Confidence is the model's output score for its selected class; "
                "it is not a calibrated real-world probability."
            )


# ============================================================
# THREAT INTELLIGENCE
# ============================================================

elif page == "Threat Intelligence":

    page_header(
        "THREAT REFERENCE",
        "Threat Intelligence",
        "Understand the grouped attack categories recognized by the multiclass model."
    )

    descriptions = [
        (
            "DDoS",
            "Distributed Denial of Service",
            "A coordinated flood of traffic intended to overwhelm a service or network resource.",
            "High-volume availability attack"
        ),
        (
            "DoS",
            "Denial of Service",
            "Traffic or requests intended to make a system or service unavailable to legitimate users.",
            "Availability disruption"
        ),
        (
            "Port Scan",
            "Network reconnaissance",
            "Repeated connection attempts across ports to discover exposed services and potential entry points.",
            "Reconnaissance"
        ),
        (
            "Brute Force",
            "Credential guessing",
            "Repeated authentication attempts intended to guess valid account credentials.",
            "Authentication attack"
        ),
        (
            "Web Attack",
            "Web application abuse",
            "Traffic patterns associated with attempts to exploit weaknesses in web applications.",
            "Application-layer attack"
        ),
        (
            "Botnet",
            "Compromised-device activity",
            "Traffic associated with devices that may be remotely controlled as part of a botnet.",
            "Commanded device activity"
        ),
        (
            "Other",
            "Rare / grouped attacks",
            "A small group containing Infiltration and Heartbleed records from the training label mapping.",
            "Limited training examples"
        )
    ]

    for name, full, desc, tag in descriptions:

        with st.expander(f"{name} · {full}"):

            st.write(desc)
            st.caption(tag)

    st.info(
        "These are general category descriptions, not live threat feeds "
        "or real-time intelligence. 'Other' had very few samples in the "
        "training dataset, so its predictions should be interpreted cautiously."
    )


# ============================================================
# ANALYSIS HISTORY
# ============================================================

elif page == "Analysis History":

    page_header(
        "LOCAL RECORDS",
        "Analysis History",
        "Review previous uploads saved on this machine."
    )

    if history.empty:

        st.info(
            "No analysis history yet. Run your first prediction from Prediction Center."
        )

    else:

        st.dataframe(
            history[
                [
                    "id",
                    "created_at",
                    "filename",
                    "model_type",
                    "total_records",
                    "normal_records",
                    "attack_records"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        selected_id = st.selectbox(
            "Select an analysis to download",
            history["id"].astype(int).tolist()
        )

        csv_data = load_saved_csv(selected_id)

        if csv_data:

            st.download_button(
                "Download selected analysis",
                data=csv_data,
                file_name=f"netguard_analysis_{selected_id}.csv",
                mime="text/csv"
            )

        with st.expander("Delete an analysis record"):

            delete_id = st.selectbox(
                "Analysis ID to delete",
                history["id"].astype(int).tolist(),
                key="delete_id"
            )

            if st.button("Delete selected history record"):

                delete_analysis(delete_id)

                st.success(
                    "History record deleted. Refreshing..."
                )

                st.rerun()


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    page_header(
        "BENCHMARKS",
        "Model Performance",
        "Held-out CIC-IDS2017 test-set evaluation results from your training reports."
    )

    binary = read_report_metrics(
        BINARY_REPORT_PATH
    )

    multi = read_report_metrics(
        MULTICLASS_REPORT_PATH
    )

    st.markdown("### Basic · Binary model")

    if binary:

        a, b, c, d = st.columns(4)

        for col, label, key in zip(
            [a, b, c, d],
            ["Accuracy", "Precision", "Recall", "F1-score"],
            ["Accuracy", "Precision", "Recall", "F1-score"]
        ):

            with col:

                metric_card(
                    label.upper(),
                    f"{binary.get(key, 0) * 100:.2f}%",
                    "Test-set metric"
                )

        if (REPORT_DIR / "confusion_matrix.png").exists():

            st.image(
                REPORT_DIR / "confusion_matrix.png",
                caption="Binary model confusion matrix",
                width=650
            )

    else:

        st.warning(
            "Binary evaluation report not found."
        )

    st.markdown("---")
    st.markdown("### Demo Premium · Multiclass model")

    if multi:

        a, b, c, d = st.columns(4)

        for col, label, key in zip(
            [a, b, c, d],
            [
                "Accuracy",
                "Macro Precision",
                "Macro Recall",
                "Macro F1"
            ],
            [
                "Accuracy",
                "Macro Precision",
                "Macro Recall",
                "Macro F1"
            ]
        ):

            with col:

                metric_card(
                    label.upper(),
                    f"{multi.get(key, 0) * 100:.2f}%",
                    "Test-set metric"
                )

        table = load_classification_table(
            MULTICLASS_REPORT_PATH
        )

        if table is not None:

            st.markdown("#### Per-category performance")

            st.dataframe(
                table.style.format({
                    "Precision": "{:.2%}",
                    "Recall": "{:.2%}",
                    "F1-score": "{:.2%}"
                }),
                use_container_width=True,
                hide_index=True
            )

        if (REPORT_DIR / "multiclass_confusion_matrix.png").exists():

            st.image(
                REPORT_DIR / "multiclass_confusion_matrix.png",
                caption="Multiclass confusion matrix",
                width=850
            )

    else:

        st.warning(
            "Multiclass evaluation report not found."
        )

    st.markdown("### Training history")

    tab1, tab2 = st.tabs([
        "Binary",
        "Multiclass"
    ])

    with tab1:

        if BINARY_HISTORY_PATH.exists():

            df = pd.read_csv(
                BINARY_HISTORY_PATH
            )

            loss_cols = [
                c for c in df.columns
                if "loss" in c.lower()
            ]

            if loss_cols:

                st.line_chart(
                    df.set_index(df.columns[0])[loss_cols]
                )

            else:

                st.dataframe(
                    df,
                    use_container_width=True
                )

        else:

            st.caption(
                "Binary training history CSV not found."
            )

    with tab2:

        if MULTICLASS_HISTORY_PATH.exists():

            df = pd.read_csv(
                MULTICLASS_HISTORY_PATH
            )

            loss_cols = [
                c for c in df.columns
                if "loss" in c.lower()
            ]

            if loss_cols:

                st.line_chart(
                    df.set_index(df.columns[0])[loss_cols]
                )

            else:

                st.dataframe(
                    df,
                    use_container_width=True
                )

        else:

            st.caption(
                "Multiclass training history CSV not found."
            )

    st.caption(
        "These figures are offline benchmark metrics from the saved "
        "evaluation reports. They are not performance measurements "
        "from the currently uploaded file. The 'Other' category had "
        "only seven test records."
    )


# ============================================================
# DATASET EXPLORER
# ============================================================

elif page == "Dataset Explorer":

    page_header(
        "TRAINING DATA",
        "Dataset Explorer",
        "Reference information about the CIC-IDS2017 data used to train NetGuard AI."
    )

    config_path = (
        REPORT_DIR / "preprocessing_config.json"
    )

    multi_config_path = (
        REPORT_DIR / "multiclass_training_config.json"
    )

    if config_path.exists():

        config = json.loads(
            config_path.read_text(
                encoding="utf-8"
            )
        )

        a, b, c = st.columns(3)

        with a:

            metric_card(
                "TRAINING RECORDS",
                f'{config.get("training_records", 0):,}'
            )

        with b:

            metric_card(
                "VALIDATION RECORDS",
                f'{config.get("validation_records", 0):,}'
            )

        with c:

            metric_card(
                "TEST RECORDS",
                f'{config.get("testing_records", 0):,}'
            )

        st.markdown("### Preprocessing configuration")

        st.write(
            f'Dataset: **{config.get("dataset", "CIC-IDS2017")}**'
        )

        st.write(
            f'Model input features: **{config.get("input_features", "—")}**'
        )

        st.write(
            "Numeric values are imputed using the median and standardized "
            "using the fitted training pipeline."
        )

        with st.expander("View input feature names"):

            st.dataframe(
                pd.DataFrame({
                    "Feature": config.get(
                        "numeric_features",
                        []
                    )
                }),
                use_container_width=True,
                hide_index=True
            )

    if multi_config_path.exists():

        mc = json.loads(
            multi_config_path.read_text(
                encoding="utf-8"
            )
        )

        st.markdown("### Grouped multiclass labels")

        st.dataframe(
            pd.DataFrame({
                "Class": mc.get(
                    "class_names",
                    CLASS_NAMES
                )
            }),
            use_container_width=True,
            hide_index=True
        )

    st.warning(
        "This page describes the model's training dataset. "
        "It does not describe the CSV currently uploaded for prediction."
    )


# ============================================================
# MODEL INFORMATION
# ============================================================

elif page == "Model Information":

    page_header(
        "TECHNICAL OVERVIEW",
        "Model Information",
        "How a network-flow CSV becomes a prediction."
    )

    st.markdown("""
    <div class="section-card">
        <b>Inference workflow</b><br><br>
        <span class="pill">CSV INPUT</span> &nbsp; → &nbsp;
        <span class="pill">VALIDATION</span> &nbsp; → &nbsp;
        <span class="pill">SAVED PREPROCESSOR</span> &nbsp; → &nbsp;
        <span class="pill">PYTORCH MODEL</span> &nbsp; → &nbsp;
        <span class="pill">PREDICTION</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Model architectures")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("""
        <div class="section-card">
            <h3>Basic model</h3>
            <h2 style="color:#65b5ff!important;">
                70 → 128 → 64 → 1
            </h2>
            <p class="small-muted">
                MLP · ReLU hidden layers · binary output · sigmoid threshold 0.50
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown("""
        <div class="section-card">
            <h3>Demo Premium model</h3>
            <h2 style="color:#65b5ff!important;">
                70 → 128 → 64 → 8
            </h2>
            <p class="small-muted">
                MLP · ReLU hidden layers · eight output logits · softmax for display scores
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Technology stack")

    st.write(
        "Python · Streamlit · PyTorch · scikit-learn · pandas · "
        "NumPy · joblib · SQLite · MLflow (training experiment tracking)"
    )

    st.markdown("### Input requirements")

    st.write(
        "Upload a CSV containing the original CIC-IDS2017 network-flow "
        "feature columns. The saved Phase 2 preprocessor is reused exactly; "
        "the app does not fit a new scaler or encoder on uploaded data."
    )

    st.warning(
        "This application analyzes exported flow records. It does not "
        "capture packets, monitor a live network, block traffic, or "
        "replace a production intrusion detection system."
    )


# ============================================================
# ABOUT
# ============================================================

elif page == "About":

    page_header(
        "THE PROJECT",
        "About NetGuard AI",
        "A machine-learning project for network intrusion classification."
    )

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">PROJECT OVERVIEW</div>
        <div class="hero-title">
            Network Intrusion Detection System
        </div>
        <div class="hero-sub">
            NetGuard AI uses trained neural networks to classify
            network-flow records and summarize potentially malicious activity.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project capabilities")

    st.write("- Binary classification: Normal vs Attack.")
    st.write("- Multiclass classification: eight grouped traffic categories.")
    st.write("- Reuses a fitted preprocessing pipeline.")
    st.write("- Stores local analysis history and allows CSV export.")
    st.write("- Tracks training experiments separately through MLflow.")

    st.markdown("### Important limitations")

    st.write(
        "- The model was trained and evaluated using CIC-IDS2017; "
        "performance on other networks is not established."
    )

    st.write(
        "- The dataset uses a random stratified split, so the test results "
        "do not prove generalization to entirely unseen networks or capture days."
    )

    st.write(
        "- The Other category had very few examples."
    )

    st.write(
        "- Uploaded CSVs must contain the expected flow features; "
        "raw PCAP files are not accepted."
    )

    st.write(
        "- Predictions are decision-support outputs, not proof that a "
        "flow is malicious or safe."
    )

    st.caption(
        "Demo Premium is a simulated product tier for presentation purposes. "
        "There is no payment integration."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#7188a5;font-size:.78rem;">
        NETGUARD AI · LOCAL NETWORK-FLOW ANALYSIS ·
        BUILT WITH PYTORCH & STREAMLIT
    </div>
    """,
    unsafe_allow_html=True
)
