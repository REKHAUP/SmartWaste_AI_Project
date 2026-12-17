from pathlib import Path
import json
import csv
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.keras"
CLASS_PATH = ROOT / "models" / "class_names.json"
HISTORY_PATH = ROOT / "results" / "classification_history.csv"
METRICS_PATH = ROOT / "results" / "metrics.json"
IMG_SIZE = (224, 224)

st.set_page_config(
    page_title="SmartWaste AI | Dashboard",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------
# 2. DARK DASHBOARD DESIGN
# --------------------------------------------------
st.markdown("""
<style>
:root {
    --bg: #10140f;
    --panel: #1b211a;
    --panel2: #222a20;
    --line: #30392c;
    --lime: #b9f56a;
    --lime2: #d5ff91;
    --muted: #aab3a3;
    --white: #f4f7ef;
}
.stApp {
    background: radial-gradient(ellipse at 18% 0%, #26391a 0%, #141b11 35%, #0e110e 78%);
    color: var(--white);
}
.block-container {
    max-width: 1600px;
    padding-top: 1.1rem;
    padding-bottom: 1.2rem;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
h1, h2, h3, h4, p, label, span { color: var(--white); }
h1 { font-size: 1.85rem !important; letter-spacing: -0.7px; }
h2 { font-size: 1.22rem !important; }
h3 { font-size: 1rem !important; }
small, .muted { color: var(--muted) !important; }
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #20291c, #171d16);
    border: 1px solid var(--line);
    border-radius: 13px;
    padding: 13px 15px;
    min-height: 105px;
}
[data-testid="stMetricLabel"] { color: #b7c0ae !important; font-size: .78rem; }
[data-testid="stMetricValue"] { color: var(--lime2) !important; font-size: 1.65rem; }
[data-testid="stMetricDelta"] { font-size: .75rem; }
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(27, 33, 26, .92);
    border: 1px solid var(--line);
    border-radius: 15px;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 7px; background: rgba(10, 14, 10, .55);
    border: 1px solid #30392c; border-radius: 30px;
    padding: 5px; margin: 5px 0 16px 0;
}
.stTabs [data-baseweb="tab"] {
    height: 35px; border-radius: 22px; padding: 0 17px;
    color: #d5ddce; background: transparent;
}
.stTabs [aria-selected="true"] {
    background: var(--lime) !important; color: #17200f !important;
}
.stTabs [data-baseweb="tab-highlight"] { background: transparent; }
.stButton > button, .stDownloadButton > button {
    border-radius: 9px; border: 1px solid #91c94c;
    background: var(--lime); color: #17200f; font-weight: 700;
    min-height: 39px;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: var(--lime2); color: #11180c; border-color: var(--lime2);
}
.stFileUploader, [data-testid="stCameraInput"] {
    background: #20271e; border: 1px dashed #60734b;
    border-radius: 12px; padding: 8px;
}
[data-testid="stImage"] img { border-radius: 10px; }
hr { border-color: #30392c !important; }
div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; }
.stAlert { border-radius: 10px; }
div[data-testid="stMarkdownContainer"] a { color: var(--lime); }
section[data-testid="stSidebar"] { background: #151b13; }
div[data-testid="stCaptionContainer"] p { color: #aab3a3 !important; }
.dashboard-brand {
    display:flex; align-items:center; gap:10px; font-weight:800;
    color:#d8ff9c; font-size:1.25rem; letter-spacing:-.4px;
}
.brand-mark {
    display:inline-flex; width:34px; height:34px; align-items:center;
    justify-content:center; border-radius:11px; background:#b9f56a;
    color:#18210f; font-size:20px;
}
.top-note {
    color:#aab3a3; font-size:.78rem; text-align:right; padding-top:9px;
}
.panel-title {
    font-size:1rem; font-weight:700; color:#f2f6ec; margin-bottom:3px;
}
.panel-sub {
    font-size:.75rem; color:#aab3a3; margin-bottom:12px;
}
.mini-card {
    background:linear-gradient(145deg,#222b1f,#1a2018);
    border:1px solid #30392c; border-radius:13px; padding:13px;
    min-height:91px;
}
.mini-label { color:#aab3a3; font-size:.72rem; }
.mini-value { color:#d2ff8c; font-size:1.45rem; font-weight:750; margin-top:5px; }
.mini-foot { color:#aab3a3; font-size:.68rem; margin-top:3px; }
.category-row {
    display:flex; align-items:center; justify-content:space-between;
    padding:9px 10px; border-bottom:1px solid #30392c;
    font-size:.84rem;
}
.category-row:last-child { border-bottom:0; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:8px; }
.result-box {
    background:linear-gradient(140deg,#26391c,#1a2416);
    border:1px solid #59763a; border-radius:13px; padding:16px;
    text-align:center;
}
.result-name { color:#d4ff91; font-size:1.5rem; font-weight:800; }
.result-score { color:#f3f7ed; font-size:1rem; margin-top:3px; }
.workflow {
    display:flex; gap:9px; align-items:center; flex-wrap:wrap;
    margin:8px 0 14px 0;
}
.workflow-step {
    background:#20291c; border:1px solid #3b4931; border-radius:9px;
    padding:9px 11px; color:#dce8d0; font-size:.76rem; flex:1;
    text-align:center; min-width:105px;
}
.workflow-arrow { color:#b9f56a; font-weight:800; }
.footer-note { color:#83907b; font-size:.7rem; text-align:center; padding-top:12px; }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. MODEL AND DATA
# --------------------------------------------------
if not MODEL_PATH.exists() or not CLASS_PATH.exists():
    st.error("Trained model not found. Run scripts/train_model.py first.")
    st.stop()

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
    class_names = json.loads(CLASS_PATH.read_text(encoding="utf-8"))
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

advice = {
    "plastic": (
        "Plastic Recycling",
        "Empty and rinse the container where appropriate. Follow local recycling rules.",
        "🧴",
    ),
    "paper": (
        "Paper Recycling",
        "Keep paper dry and clean. Flatten cardboard before recycling.",
        "📄",
    ),
    "metal": (
        "Metal Recycling",
        "Empty containers and follow local metal-recycling guidance.",
        "🥫",
    ),
    "organic": (
        "Wet Waste / Compost",
        "Place accepted food scraps and biodegradable waste in the organic-waste stream.",
        "🍃",
    ),
}

metrics = {}
if METRICS_PATH.exists():
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        metrics = {}

accuracy = metrics.get("test_accuracy")
history_df = pd.DataFrame()
if HISTORY_PATH.exists():
    try:
        history_df = pd.read_csv(HISTORY_PATH)
    except Exception:
        history_df = pd.DataFrame()

total_saved = len(history_df)
average_conf = (
    float(history_df["confidence"].mean() * 100)
    if total_saved and "confidence" in history_df.columns else None
)

# --------------------------------------------------
# 4. TOP HEADER
# --------------------------------------------------
head1, head2 = st.columns([2.4, 1])
with head1:
    st.markdown(
        '<div class="dashboard-brand"><span class="brand-mark">♻</span>'
        'SmartWaste AI <span style="font-size:.72rem;color:#9eae8d;'
        'font-weight:400;">| ECO CLASSIFICATION</span></div>',
        unsafe_allow_html=True,
    )
with head2:
    st.markdown(
        '<div class="top-note">● SYSTEM ONLINE &nbsp; • &nbsp; '
        'MobileNetV2 Deep Learning</div>',
        unsafe_allow_html=True,
    )

st.markdown("<hr style='margin:10px 0 12px 0;'>", unsafe_allow_html=True)

tabs = st.tabs(["Dashboard", "Classify Waste", "Analytics", "History", "How It Works"])

# --------------------------------------------------
# 5. DASHBOARD TAB
# --------------------------------------------------
with tabs[0]:
    title_col, status_col = st.columns([2, 1])
    with title_col:
        st.markdown("# Dashboard")
        st.caption("AI-powered waste segregation overview and live classification.")
    with status_col:
        st.markdown(
            '<div class="top-note">SMART SORTING CONSOLE<br>'
            '<span style="color:#d4ff91;">● Ready for image input</span></div>',
            unsafe_allow_html=True,
        )

    # Main KPI cards
    k1, k2, k3, k4 = st.columns(4, gap="small")
    k1.metric("Images Classified", total_saved, help="Predictions saved to history.")
    k2.metric("Test Accuracy", f"{accuracy * 100:.2f}%" if accuracy is not None else "N/A")
    k3.metric("Average Confidence", f"{average_conf:.1f}%" if average_conf is not None else "N/A")
    k4.metric("Waste Categories", len(class_names))

    st.write("")
    left, middle, right = st.columns([1.03, 1.08, 1.75], gap="small")

    with left:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Waste categories</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-sub">Four supported material groups</div>', unsafe_allow_html=True)
            category_info = [
                ("#b9f56a", "Plastic", "🧴"),
                ("#76a9ff", "Paper", "📄"),
                ("#c2c9bd", "Metal", "🥫"),
                ("#e6c65a", "Organic", "🍃"),
            ]
            for color, name, emoji in category_info:
                st.markdown(
                    f'<div class="category-row"><span><i class="dot" '
                    f'style="background:{color};"></i>{emoji} &nbsp;{name}</span>'
                    f'<span style="color:#9eaa96;font-size:.72rem;">Supported</span></div>',
                    unsafe_allow_html=True,
                )
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="panel-title">Model configuration</div>', unsafe_allow_html=True)
            st.caption("Architecture: MobileNetV2")
            st.caption("Input: RGB • 224 × 224 pixels")
            st.caption("Framework: TensorFlow / Keras")

    with middle:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Quick classify</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-sub">Upload a photo to get an AI prediction</div>', unsafe_allow_html=True)
            quick_source = st.radio(
                "Image source", ["Upload", "Camera"], horizontal=True,
                label_visibility="collapsed", key="dashboard_source",
            )
            if quick_source == "Upload":
                quick_image = st.file_uploader(
                    "Choose image", type=["jpg", "jpeg", "png"],
                    key="dashboard_upload", label_visibility="collapsed",
                )
            else:
                quick_image = st.camera_input("Capture waste", key="dashboard_camera")
            if quick_image is not None:
                try:
                    preview = Image.open(quick_image).convert("RGB")
                    st.image(preview, use_container_width=True)
                    if st.button("✨ Analyse image", type="primary", use_container_width=True, key="dash_predict"):
                        with st.spinner("Analysing image with MobileNetV2..."):
                            prepared = ImageOps.fit(preview, IMG_SIZE)
                            arr = np.asarray(prepared, dtype=np.float32)
                            arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
                            probs = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
                            idx = int(np.argmax(probs))
                            label = class_names[idx].lower()
                            st.session_state["last_result"] = {
                                "label": label,
                                "confidence": float(probs[idx]),
                                "probs": {class_names[i]: float(probs[i]) for i in range(len(class_names))},
                                "filename": getattr(quick_image, "name", "camera_capture.jpg"),
                            }
                        st.rerun()
                except Exception as exc:
                    st.error(f"Could not process this image: {exc}")
            else:
                st.caption("Your selected image preview and prediction will appear here.")

    with right:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Classification overview</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-sub">Latest prediction and model status</div>', unsafe_allow_html=True)
            result = st.session_state.get("last_result")
            if result:
                label = result["label"]
                confidence = result["confidence"]
                bin_name, recommendation, emoji = advice.get(
                    label, ("Check local rules", "Verify the material before disposal.", "♻️")
                )
                st.markdown(
                    f'<div class="result-box"><div style="font-size:30px;">{emoji}</div>'
                    f'<div class="result-name">{label.upper()}</div>'
                    f'<div class="result-score">{confidence * 100:.1f}% confidence</div>'
                    f'<div style="color:#c1d0b5;font-size:.75rem;margin-top:7px;">'
                    f'Suggested: {bin_name}</div></div>',
                    unsafe_allow_html=True,
                )
                st.caption(recommendation)
                if confidence < 0.60:
                    st.warning("Low confidence: retake a clear photo and verify the result.")
                if st.button("Save this prediction", key="dash_save", use_container_width=True):
                    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
                    exists = HISTORY_PATH.exists()
                    with HISTORY_PATH.open("a", newline="", encoding="utf-8") as file:
                        writer = csv.DictWriter(
                            file, fieldnames=["timestamp", "filename", "predicted_category", "confidence"]
                        )
                        if not exists:
                            writer.writeheader()
                        writer.writerow({
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "filename": result["filename"],
                            "predicted_category": label,
                            "confidence": round(confidence, 5),
                        })
                    st.success("Prediction saved to history.")
                    st.rerun()
            else:
                st.markdown(
                    '<div class="result-box"><div style="font-size:30px;">♻️</div>'
                    '<div class="result-name">Awaiting image</div>'
                    '<div class="result-score">Your AI result will appear here</div></div>',
                    unsafe_allow_html=True,
                )
                st.caption("Choose an image in this panel or open Classify Waste.")

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="panel-title">Recent activity</div>', unsafe_allow_html=True)
            if total_saved:
                recent = history_df.tail(3)
                for _, row in recent.iterrows():
                    st.caption(
                        f"• {str(row.get('predicted_category', '')).title()} "
                        f"— {float(row.get('confidence', 0)) * 100:.1f}%"
                    )
            else:
                st.caption("No saved predictions yet.")

    st.write("")
    lower_left, lower_right = st.columns([1.15, 1], gap="small")
    with lower_left:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Model performance</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-sub">Held-out test-set evaluation</div>', unsafe_allow_html=True)
            report = metrics.get("classification_report", {})
            perf_rows = []
            for cls in class_names:
                if cls in report:
                    perf_rows.append({
                        "Category": cls.title(),
                        "Precision": report[cls].get("precision", 0),
                        "Recall": report[cls].get("recall", 0),
                        "F1-score": report[cls].get("f1-score", 0),
                    })
            if perf_rows:
                perf = pd.DataFrame(perf_rows).set_index("Category")
                st.dataframe(perf.style.format("{:.2f}"), use_container_width=True, height=190)
            else:
                st.caption("Per-category metrics are not available.")

    with lower_right:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Saved predictions by category</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-sub">Distribution from your local history file</div>', unsafe_allow_html=True)
            if total_saved and "predicted_category" in history_df.columns:
                counts = history_df["predicted_category"].value_counts()
                st.bar_chart(counts, height=190, color="#b9f56a")
            else:
                st.caption("Save a few predictions to populate this chart.")

# --------------------------------------------------
# 6. CLASSIFICATION TAB
# --------------------------------------------------
with tabs[1]:
    st.markdown("## Classify Waste")
    st.caption("Upload an image or capture one with your camera. One dominant waste item per image works best.")
    input_col, preview_col = st.columns([1, 1], gap="medium")
    with input_col:
        source = st.radio("Choose image source", ["Upload image", "Use camera"], horizontal=True, key="classify_source")
        if source == "Upload image":
            uploaded = st.file_uploader("Select JPG, JPEG or PNG", type=["jpg", "jpeg", "png"], key="classify_upload")
        else:
            uploaded = st.camera_input("Take a waste photo", key="classify_camera")
    with preview_col:
        image = None
        if uploaded is not None:
            try:
                image = Image.open(uploaded).convert("RGB")
                st.image(image, caption="Selected waste image", use_container_width=True)
            except Exception as exc:
                st.error(f"Could not open this image: {exc}")
        else:
            st.info("Image preview will appear here.")
    if uploaded is not None and image is not None:
        if st.button("✨ Classify Waste Now", type="primary", use_container_width=True, key="classify_predict"):
            try:
                with st.spinner("MobileNetV2 is analysing your image..."):
                    prepared = ImageOps.fit(image, IMG_SIZE)
                    arr = np.asarray(prepared, dtype=np.float32)
                    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
                    probs = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
                    idx = int(np.argmax(probs))
                    label = class_names[idx].lower()
                    st.session_state["last_result"] = {
                        "label": label,
                        "confidence": float(probs[idx]),
                        "probs": {class_names[i]: float(probs[i]) for i in range(len(class_names))},
                        "filename": getattr(uploaded, "name", "camera_capture.jpg"),
                    }
                st.rerun()
            except Exception as exc:
                st.error(f"Could not process this image: {exc}")

    result = st.session_state.get("last_result")
    if result:
        label, confidence = result["label"], result["confidence"]
        bin_name, recommendation, emoji = advice.get(label, ("Check local rules", "Verify the category.", "♻️"))
        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted category", label.title())
        c2.metric("AI confidence", f"{confidence * 100:.1f}%")
        c3.metric("Suggested disposal", bin_name)
        st.markdown(
            f'<div class="result-box"><div style="font-size:34px;">{emoji}</div>'
            f'<div class="result-name">{label.upper()}</div>'
            f'<div class="result-score">{confidence * 100:.1f}% confidence</div>'
            f'<p style="color:#c1d0b5;">{recommendation}</p></div>',
            unsafe_allow_html=True,
        )
        if confidence < 0.60:
            st.warning("Low-confidence prediction. Retake the photo with one item clearly visible and good lighting.")
        probs_df = pd.DataFrame({
            "Category": list(result["probs"].keys()),
            "Probability (%)": [v * 100 for v in result["probs"].values()],
        }).sort_values("Probability (%)", ascending=False)
        st.markdown("### Probability by category")
        st.bar_chart(probs_df.set_index("Category"), color="#b9f56a")
        if st.button("💾 Save prediction to history", use_container_width=True, key="classify_save"):
            HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
            exists = HISTORY_PATH.exists()
            with HISTORY_PATH.open("a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=["timestamp", "filename", "predicted_category", "confidence"])
                if not exists:
                    writer.writeheader()
                writer.writerow({
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "filename": result["filename"],
                    "predicted_category": label,
                    "confidence": round(confidence, 5),
                })
            st.success("Prediction saved successfully.")
            st.rerun()

# --------------------------------------------------
# 7. ANALYTICS TAB
# --------------------------------------------------
with tabs[2]:
    st.markdown("## Model Analytics")
    st.caption("Measured evaluation results from the held-out test dataset.")
    if accuracy is not None:
        st.metric("Test accuracy", f"{accuracy * 100:.2f}%")
    st.info("Test accuracy measures overall performance on the held-out dataset. Individual prediction confidence is a different value.")
    report = metrics.get("classification_report", {})
    rows = []
    for cls in class_names:
        if cls in report:
            rows.append({
                "Category": cls.title(),
                "Precision": report[cls].get("precision", 0),
                "Recall": report[cls].get("recall", 0),
                "F1-score": report[cls].get("f1-score", 0),
                "Support": report[cls].get("support", 0),
            })
    if rows:
        st.markdown("### Category-wise performance")
        st.dataframe(pd.DataFrame(rows).set_index("Category").style.format({
            "Precision": "{:.2f}", "Recall": "{:.2f}", "F1-score": "{:.2f}", "Support": "{:.0f}"
        }), use_container_width=True)
    graph1, graph2 = st.columns(2)
    for col, filename, caption in [
        (graph1, "accuracy.png", "Training and validation accuracy"),
        (graph2, "loss.png", "Training and validation loss"),
    ]:
        path = ROOT / "results" / filename
        with col:
            if path.exists():
                st.image(str(path), caption=caption, use_container_width=True)
    confusion_path = ROOT / "results" / "confusion_matrix.png"
    if confusion_path.exists():
        st.markdown("### Confusion matrix")
        st.image(str(confusion_path), use_container_width=True)

    # --------------------------------------------------
    # REAL-WORLD CASE STUDY EVALUATION
    # --------------------------------------------------
    st.markdown("---")
    st.markdown("## Real-World Case Study Evaluation")
    st.caption("Evaluation using independently collected real-world waste photographs.")

    case_metrics_path = ROOT / "results" / "case_study_metrics.json"
    case_predictions_path = ROOT / "results" / "case_study_predictions.csv"

    if case_metrics_path.exists():
        with open(case_metrics_path, "r", encoding="utf-8") as file:
            case_metrics = json.load(file)

        case_accuracy = case_metrics.get("accuracy", 0)
        n_images = case_metrics.get("n_images", 0)
        correct_count = round(case_accuracy * n_images)
        incorrect_count = n_images - correct_count

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Real-world accuracy", f"{case_accuracy * 100:.2f}%")
        metric2.metric("Correct predictions", correct_count)
        metric3.metric("Incorrect predictions", incorrect_count)

        st.info(
            "These results come from an independent real-world image collection, "
            "separate from the original held-out test dataset."
        )

        case_report = case_metrics.get("classification_report", {})
        case_rows = []

        for cls in class_names:
            if cls in case_report:
                case_rows.append({
                    "Category": cls.title(),
                    "Precision": case_report[cls].get("precision", 0),
                    "Recall": case_report[cls].get("recall", 0),
                    "F1-score": case_report[cls].get("f1-score", 0),
                    "Support": case_report[cls].get("support", 0),
                })

        if case_rows:
            st.markdown("### Real-world category-wise performance")
            st.dataframe(
                pd.DataFrame(case_rows).set_index("Category").style.format({
                    "Precision": "{:.2f}",
                    "Recall": "{:.2f}",
                    "F1-score": "{:.2f}",
                    "Support": "{:.0f}",
                }),
                use_container_width=True,
            )

        st.markdown("### Real-world confusion matrix")
        cm = case_metrics.get("confusion_matrix", [])
        if cm:
            st.dataframe(
                pd.DataFrame(
                    cm,
                    index=[name.title() for name in class_names],
                    columns=[name.title() for name in class_names],
                ),
                use_container_width=True,
            )

        if case_predictions_path.exists():
            st.markdown("### Individual image predictions")
            case_df = pd.read_csv(case_predictions_path)
            st.dataframe(case_df, use_container_width=True)

    else:
        st.warning("Real-world case study results are not available yet.")


# --------------------------------------------------
# 8. HISTORY TAB
# --------------------------------------------------
with tabs[3]:
    st.markdown("## Prediction History")
    if HISTORY_PATH.exists():
        try:
            df = pd.read_csv(HISTORY_PATH)
            if not df.empty:
                h1, h2, h3 = st.columns(3)
                h1.metric("Total saved predictions", len(df))
                h2.metric("Average confidence", f"{df['confidence'].mean() * 100:.1f}%")
                h3.metric("Unique categories", df["predicted_category"].nunique())
                st.markdown("### Category distribution")
                st.bar_chart(df["predicted_category"].value_counts(), color="#b9f56a")
                st.markdown("### Recent records")
                st.dataframe(df.tail(30), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download history CSV", df.to_csv(index=False).encode("utf-8"),
                    file_name="smartwaste_prediction_history.csv", mime="text/csv",
                )
            else:
                st.info("Your prediction history is currently empty.")
        except Exception as exc:
            st.error(f"Could not read prediction history: {exc}")
    else:
        st.info("No saved predictions yet. Classify an image and save the result.")

# --------------------------------------------------
# 9. HOW IT WORKS TAB
# --------------------------------------------------
with tabs[4]:
    st.markdown("## How SmartWaste AI works")
    st.caption("The complete image-to-prediction process, from upload to disposal guidance.")
    st.markdown("""
    <div class="workflow">
      <div class="workflow-step">📷 Image upload / camera</div><div class="workflow-arrow">→</div>
      <div class="workflow-step">🖼️ RGB + resize 224×224</div><div class="workflow-arrow">→</div>
      <div class="workflow-step">🧠 MobileNetV2</div><div class="workflow-arrow">→</div>
      <div class="workflow-step">📊 Class probabilities</div><div class="workflow-arrow">→</div>
      <div class="workflow-step">♻️ Category + guidance</div>
    </div>
    """, unsafe_allow_html=True)
    steps = [
        ("01 · Image input", "The user uploads a waste image or captures a photo using the device camera."),
        ("02 · Preprocessing", "The image is converted to RGB, fitted to 224 × 224 pixels and normalized using MobileNetV2 preprocessing."),
        ("03 · Feature extraction", "The MobileNetV2 network extracts visual features such as edges, textures, shapes and patterns."),
        ("04 · Classification", "The trained classification head produces a probability for each of the four waste categories."),
        ("05 · Prediction", "The application selects the category with the highest predicted probability and displays its confidence."),
        ("06 · Disposal guidance", "The application displays a suggested waste stream and practical disposal guidance."),
    ]
    a, b = st.columns(2)
    for i, (heading, description) in enumerate(steps):
        with (a if i % 2 == 0 else b):
            with st.container(border=True):
                st.markdown(f"**{heading}**")
                st.caption(description)
    st.markdown("### Technology stack")
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Language", "Python")
    t2.metric("Deep learning", "TensorFlow")
    t3.metric("Architecture", "MobileNetV2")
    t4.metric("Interface", "Streamlit")
    st.warning("SmartWaste AI performs image classification and decision support. It does not physically sort or recycle waste. Always follow local waste-disposal rules.")

st.markdown(
    '<div class="footer-note">SMARTWASTE AI • AI-BASED GARBAGE CLASSIFICATION USING MOBILENETV2</div>',
    unsafe_allow_html=True)