from pathlib import Path
import json, csv
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.keras"
CLASS_PATH = ROOT / "models" / "class_names.json"
HISTORY_PATH = ROOT / "results" / "classification_history.csv"
METRICS_PATH = ROOT / "results" / "metrics.json"
IMG_SIZE = (224, 224)

st.set_page_config(page_title="SmartWaste AI", page_icon="♻️", layout="wide")
st.title("♻️ SmartWaste AI")
st.caption("AI-based garbage classification using MobileNetV2")
st.write("Upload a waste image or capture one using your camera. The model predicts one of four categories.")

if not MODEL_PATH.exists() or not CLASS_PATH.exists():
    st.error("Trained model not found. Run scripts/train_model.py first and make sure models/best_model.keras and models/class_names.json exist.")
    st.stop()

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()
class_names = json.loads(CLASS_PATH.read_text())
advice = {
    "plastic": ("Plastic recycling bin", "Empty and rinse the container where appropriate. Follow local recycling rules."),
    "paper": ("Paper recycling bin", "Keep paper dry and clean. Flatten cardboard before recycling."),
    "metal": ("Metal recycling bin", "Empty food or drink containers and follow local metal recycling guidance."),
    "organic": ("Wet waste / compost bin", "Place food scraps and other accepted biodegradable waste in the organic-waste stream.")
}

with st.sidebar:
    st.header("About the project")
    st.write("Model: MobileNetV2")
    st.write("Classes: Plastic, Paper, Metal, Organic")
    st.write("Input size: 224 × 224 RGB")
    st.info("Predictions are decision support, not a substitute for local waste rules. Mixed or composite items may be difficult to classify.")

left, right = st.columns([1, 1])
with left:
    st.subheader("1. Provide an image")
    source = st.radio("Input method", ["Upload image", "Use camera"], horizontal=True)
    uploaded = st.file_uploader("Choose a waste image", type=["jpg", "jpeg", "png"]) if source == "Upload image" else st.camera_input("Take a photo of one waste item")

with right:
    st.subheader("2. Prediction")
    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Input image", use_container_width=True)
            if st.button("Classify waste", type="primary", use_container_width=True):
                prepared = ImageOps.fit(image, IMG_SIZE)
                arr = np.asarray(prepared, dtype=np.float32)
                arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
                probs = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
                idx = int(np.argmax(probs))
                label = class_names[idx].lower()
                confidence = float(probs[idx])
                st.session_state["last_result"] = {
                    "label": label, "confidence": confidence,
                    "probs": {class_names[i]: float(probs[i]) for i in range(len(class_names))},
                    "filename": getattr(uploaded, "name", "camera_capture.jpg")
                }
        except Exception as exc:
            st.error(f"Could not process this image: {exc}")

result = st.session_state.get("last_result")
if result:
    label = result["label"]
    confidence = result["confidence"]
    bin_name, recommendation = advice[label]
    st.divider()
    st.subheader("3. Classification result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted category", label.title())
    c2.metric("Confidence", f"{confidence*100:.1f}%")
    c3.metric("Suggested bin", bin_name)
    if confidence < 0.60:
        st.warning("Low-confidence prediction. Please retake the photo with one item clearly visible and good lighting. Do not rely on this result without checking.")
    else:
        st.success(f"Suggested action: {recommendation}")
    st.write("Class probabilities")
    st.bar_chart(pd.Series(result["probs"], name="Probability"))
    if st.button("Save this result to history"):
        HISTORY_PATH.parent.mkdir(exist_ok=True)
        exists = HISTORY_PATH.exists()
        with HISTORY_PATH.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["timestamp", "filename", "predicted_category", "confidence"])
            if not exists:
                writer.writeheader()
            writer.writerow({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "filename": result["filename"],
                "predicted_category": label,
                "confidence": round(confidence, 5)
            })
        st.toast("Classification saved.")

st.divider()
st.header("Dashboard and history")
if HISTORY_PATH.exists():
    df = pd.read_csv(HISTORY_PATH)
    a, b = st.columns(2)
    a.metric("Total saved classifications", len(df))
    b.metric("Average confidence", f"{df['confidence'].mean()*100:.1f}%")
    st.bar_chart(df["predicted_category"].value_counts())
    st.dataframe(df.tail(20), use_container_width=True)
else:
    st.info("No saved predictions yet. Classify an image and select 'Save this result to history'.")

if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text())
    st.header("Model evaluation")
    st.metric("Held-out test accuracy", f"{metrics['test_accuracy']*100:.2f}%")
    st.caption("This value is generated by the training script from the held-out test set.")
    report = metrics.get("classification_report", {})
    rows = []
    for cls in class_names:
        if cls in report:
            rows.append({"Class": cls.title(), "Precision": report[cls]["precision"],
                         "Recall": report[cls]["recall"], "F1-score": report[cls]["f1-score"]})
    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("Class"), use_container_width=True)
