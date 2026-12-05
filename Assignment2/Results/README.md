# PlantVillage – Results

This folder contains the results from my **Applied Deep Learning – Assignment 2** experiments. I used a pretrained MobileNetV2 model to classify images into 38 plant and disease categories, and compared training without augmentation, with augmentation, and after fine-tuning.

## Results summary

| Run | Training images | Validation images | Test images | Selected model | Test accuracy | Macro F1 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Quick start (`QUICK_START=True`) | 4,540 | 1,130 | 1,140 | Fine-tuned MobileNetV2 | 93.33% | 93.25% |
| Full dataset (`QUICK_START=False`) | 34,741 | 8,615 | 10,948 | Fine-tuned MobileNetV2 | 71.47% | — |

The fine-tuned model had the highest validation accuracy in both runs. The full-dataset test accuracy was lower, so I have kept the two runs separate rather than treating the quick-start result as the final accuracy for all images.

## Files

- `metrics.json` – settings, image counts, selected model and evaluation metrics.
- `classification_report.txt` – precision, recall and F1-score for each category.
- `confusion_matrix.png` – correct and incorrect classifications across the 38 categories.
- `wrong_predictions.png` – examples where the model predicted the wrong category.
- `validation_accuracy.png` – validation accuracy during training and fine-tuning.

These files are produced by the notebook. Each run should have its **own results folder**, because rerunning the notebook can overwrite files with the same names. The model (`plantvillage_improved_model.keras`) is saved separately from the result images and reports.

The main assignment README explains the dataset preparation, training steps, what I learned, and the limitations in more detail.
