# Project Presentation — 10 Slides

1. **Title:** SmartWaste AI — Garbage Classification Using MobileNetV2.
2. **Problem:** Waste segregation is difficult when users cannot identify the correct disposal stream.
3. **Objectives:** Four-class classification, live app, metrics and real-world case study.
4. **Dataset:** Sources, class counts, label mapping (cardboard -> paper), organic data source and sample images.
5. **Preprocessing:** RGB, 224×224, MobileNetV2 preprocessing, augmentation, 70/15/15 split.
6. **Model:** ImageNet-pretrained MobileNetV2, frozen feature extractor, four-class softmax head, fine-tuning.
7. **Application:** Upload/camera -> prediction -> confidence -> disposal advice -> history.
8. **Evaluation:** Actual accuracy, precision, recall, F1 and confusion matrix.
9. **Case study:** Actual college-like sample, capture conditions, real-world accuracy and error analysis.
10. **Conclusion and future work:** What works, limitations, additional classes and multi-object detection.

Use actual screenshots and measured results. Do not place placeholder metrics on the final slides.
