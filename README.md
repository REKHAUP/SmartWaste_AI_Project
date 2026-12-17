# SmartWaste AI — Garbage Classification using MobileNetV2

A four-class image-classification project for **plastic, paper, metal and organic waste**. It uses MobileNetV2 transfer learning and a Streamlit live application.

## What is included

- Dataset preparation and 70/15/15 train-validation-test split.
- MobileNetV2 transfer learning with ImageNet weights.
- Data augmentation, early stopping, checkpointing and optional fine-tuning.
- Accuracy, per-class precision, recall, F1-score and confusion matrix.
- Streamlit app with image upload and camera capture.
- Classification history stored in CSV.
- Separate real-world case-study evaluation script.

## Important dataset notes

The original TrashNet dataset has 2,527 images in six categories: cardboard, glass, metal, paper, plastic and trash. It does **not** contain an organic class. In this project:
- `cardboard` is merged into the requested `paper` output class.
- `glass` and `trash` are not used as output classes.
- You must supply a separate labelled `organic` image folder.
- The model is a four-class classifier. It is not a general-purpose detector for every object or mixed waste.

Dataset source: https://github.com/garythung/trashnet

## Step 1 — Set up the environment

Recommended: Google Colab with GPU runtime for training. You can also run locally with Python 3.10–3.11.

```bash
pip install -r requirements.txt
```

## Step 2 — Arrange your dataset

Put images into these folders:

```text
data/raw/
  plastic/
  paper/
  cardboard/   # optional; merged into paper
  metal/
  organic/
```

Use JPG, JPEG, PNG, BMP or WEBP. Aim for at least 100–200 images per class if possible. A smaller dataset can run, but results may be unstable. Ensure labels are correct and remove corrupt/duplicate images.

For TrashNet, download the dataset from the original repository or a trusted mirror and copy its `plastic`, `paper`, `cardboard`, and `metal` folders into `data/raw/`. Download/collect a separately labelled organic/food-waste image set and copy it to `data/raw/organic/`.

## Step 3 — Preprocess and split

From the project root:

```bash
python scripts/prepare_dataset.py
```

This resizes at loading time to 224x224, maps cardboard to paper, and creates 70% train, 15% validation, 15% test splits. The script copies files into `data/splits/`.

Do not place multiple near-identical views of the same physical item in different splits. For a more rigorous experiment, group images by physical item/session before splitting.

## Step 4 — Train MobileNetV2

```bash
python scripts/train_model.py
```

The script:
1. Loads ImageNet-pretrained MobileNetV2 without its original top classifier.
2. Freezes the base and trains a new four-class classification head.
3. Unfreezes the last 30 base layers and fine-tunes at a low learning rate.
4. Saves `models/best_model.keras` and `models/class_names.json`.
5. Saves accuracy/loss plots, confusion matrix and classification report in `results/`.

Training time depends on GPU/CPU and dataset size. If training is slow, set `EPOCHS_HEAD=5` and `EPOCHS_FINE=2` in the environment; do not claim results before training completes.

## Google Colab quick workflow

1. Upload this project ZIP to Google Drive and extract it in Drive, or upload the project folder to Colab.
2. In Colab, mount Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/SmartWaste_AI_Project
!pip install -r requirements.txt
```

3. Upload/copy the image folders into `data/raw/`.
4. Run:

```python
!python scripts/prepare_dataset.py
!python scripts/train_model.py
```

5. Confirm that `models/best_model.keras`, `models/class_names.json` and `results/metrics.json` exist. Keep the model and results in Drive.

## Step 5 — Run the live application

From the project root:

```bash
streamlit run app/app.py
```

Open the local Streamlit URL shown in the terminal. On Colab, Streamlit needs a supported tunnel or a deployment environment; easiest for a demo is to run the app locally in VS Code after downloading the trained model. Do not expose a public tunnel without understanding its access settings.

Application features:
- Upload an image or capture one with the camera.
- Predict one of the four classes.
- Show confidence and class probabilities.
- Recommend a suitable waste stream.
- Save prediction history to `results/classification_history.csv`.
- Show model evaluation metrics when available.

## Step 6 — Conduct the case study

Suggested title: **A Case Study of Image-Based Waste Classification in a College Environment**.

1. Collect new photographs of individual waste items in your college/home environment. Use different backgrounds, lighting, angles and object conditions.
2. Label each image with its actual category.
3. Put the new images in:

```text
case_study/real_world_images/
  metal/
  organic/
  paper/
  plastic/
```

4. Aim for 25–50 new images per class if time permits. These must not be training/test duplicates.
5. Run:

```bash
python scripts/evaluate_case_study.py
```

6. Use `results/case_study_metrics.json` and `results/case_study_predictions.csv` to report the actual real-world accuracy and errors.
7. Inspect wrong predictions and discuss possible causes such as lighting, occlusion, background, dirt, crushed objects, composite packaging and class similarity.

**Do not write invented results.** If fewer images are collected, report the exact sample count and explain this as a limitation.

## Case-study observation sheet

Use these columns:
- Image ID
- Actual category
- Predicted category
- Confidence
- Correct/incorrect
- Lighting (good/medium/poor)
- Background (plain/cluttered)
- Condition (clean/dirty/crumpled)
- Remarks

## Evaluation definitions

- Accuracy = correct predictions / all predictions.
- Precision for a class = TP / (TP + FP).
- Recall for a class = TP / (TP + FN).
- F1-score = 2 × precision × recall / (precision + recall).

Use macro-average precision/recall/F1 when comparing classes equally, especially if class counts differ.

## Known limitations (include in report)

- Only four target classes are supported.
- Cardboard is grouped with paper for the four-class requirement.
- Glass and mixed/general trash are not classified.
- A single dominant item should be photographed; multiple objects may confuse the classifier.
- Softmax confidence is not a guarantee of correctness.
- A camera classifier recommends a bin; it does not physically sort waste.
- Recycling rules differ by location, so the application advice is general.

## Troubleshooting

- `Trained model not found`: complete training and verify model files exist.
- `No images found`: check folder names and image extensions.
- Missing class error: each of the four class folders needs images.
- TensorFlow installation errors: use a fresh Colab runtime or Python 3.10/3.11 environment.
- App too slow on CPU: use a smaller batch for training; inference uses one image at a time.

## Suggested project report chapters

1. Abstract
2. Introduction and problem statement
3. Objectives and scope
4. Literature review / existing system
5. Proposed methodology and system architecture
6. Dataset collection and preprocessing
7. MobileNetV2 model design and training
8. Application implementation
9. Experimental results and evaluation
10. College case study
11. Limitations and future enhancement
12. Conclusion and references

## References

1. Thung, G. and Yang, M. (2016), TrashNet: Dataset of Images of Trash, https://github.com/garythung/trashnet
2. TensorFlow, MobileNetV2 API, https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2
3. TensorFlow, Transfer learning and fine-tuning guide, https://www.tensorflow.org/guide/keras/transfer_learning
4. Streamlit, file uploader documentation, https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader

..\.venv\Scripts\Activate.ps1
streamlit run app/app.py