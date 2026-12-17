"""
Evaluate a separate real-world case-study folder.
Expected layout:
case_study/real_world_images/{metal,organic,paper,plastic}/image files
These images must be new, not used for model training or validation.
"""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

ROOT = Path(__file__).resolve().parents[1]
MODEL = tf.keras.models.load_model(ROOT/"models"/"best_model.keras")
CLASSES = json.loads((ROOT/"models"/"class_names.json").read_text())
DATA = ROOT/"case_study"/"real_world_images"
OUT = ROOT/"results"
rows, y_true, y_pred = [], [], []
for true_label in CLASSES:
    folder = DATA/true_label
    if not folder.exists():
        continue
    for path in folder.rglob("*"):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        try:
            im = ImageOps.fit(Image.open(path).convert("RGB"), (224, 224))
            x = np.asarray(im, dtype=np.float32)
            x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
            p = MODEL.predict(x[None, ...], verbose=0)[0]
            pred = CLASSES[int(np.argmax(p))]
            conf = float(np.max(p))
            y_true.append(true_label)
            y_pred.append(pred)
            rows.append({"filename": path.name, "actual": true_label,
                         "predicted": pred, "confidence": conf,
                         "correct": true_label == pred})
        except Exception as e:
            print("Skipped", path, e)

if not rows:
    raise SystemExit("No case-study images found. Add new labelled images to case_study/real_world_images/<class>/.")

import pandas as pd
df = pd.DataFrame(rows)
OUT.mkdir(exist_ok=True)
df.to_csv(OUT/"case_study_predictions.csv", index=False)
report = classification_report(y_true, y_pred, labels=CLASSES, target_names=CLASSES,
                               output_dict=True, zero_division=0)
summary = {"n_images": len(rows), "accuracy": float(accuracy_score(y_true, y_pred)),
           "classification_report": report,
           "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()}
(OUT/"case_study_metrics.json").write_text(json.dumps(summary, indent=2))
print("Case-study images:", len(rows))
print("Real-world accuracy:", round(summary["accuracy"]*100, 2), "%")
print(classification_report(y_true, y_pred, labels=CLASSES, target_names=CLASSES, zero_division=0))
print("Saved case study predictions and metrics to results/.")
