# Case Study Protocol
## AI-Based Waste Classification in a College Environment

### Aim
To assess whether a MobileNetV2-based image classifier can classify individual plastic, paper, metal and organic waste items photographed in a college-like environment.

### Research questions
1. What is the accuracy of the model on new, real-world images?
2. Which waste class is most frequently confused with another?
3. Do lighting, background clutter and item condition appear to affect predictions?
4. How useful are the model's predictions and bin recommendations as decision support?

### Method
- Study setting: college campus / cafeteria / classroom surroundings (record the actual setting).
- Sampling: convenience sampling of individual waste items.
- Classes: plastic, paper, metal, organic.
- Suggested sample: 25–50 images per class, if available.
- Image capture: phone camera; vary angle, distance, lighting and background.
- Ground truth: category assigned manually before prediction.
- Test independence: case-study images must not be in the training, validation or test dataset.
- Procedure: capture -> label -> run app/model -> record prediction/confidence -> mark correct/incorrect.

### Variables to record
Image ID, actual class, predicted class, confidence, lighting, background, condition, correctness and notes.

### Analysis
Report:
- Total number of images.
- Number and percentage correct.
- Overall accuracy.
- Per-class precision, recall and F1-score.
- Confusion matrix.
- Error examples and observed conditions.

### Results table (fill only after conducting the test)
| Class | Images tested | Correct | Accuracy |
|---|---:|---:|---:|
| Plastic | | | |
| Paper | | | |
| Metal | | | |
| Organic | | | |
| Overall | | | |

### Ethics and limitations
Do not photograph identifiable people without permission. Do not claim the study represents all college waste. This is an image-classification prototype, not an automated physical sorting machine. State the sample size and limitations honestly.
