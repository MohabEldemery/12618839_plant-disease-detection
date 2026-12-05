# Plant disease detection with PlantVillage — Assignment 2

**Course:** Applied Deep Learning  
**Assignment:** 2 — Hacking  
**Matriculation number:** 12618839

## 1. What this project is about

For this assignment, I worked on detecting plant diseases from leaf photographs. My first experiments were with the smaller Beans dataset, which helped me understand the basic image-classification process. After that I moved to **PlantVillage**, because it contains more types of plants and diseases and is a better challenge for a classifier.

My main question was: **Can I improve a pretrained image classifier by adding data augmentation or by fine-tuning part of the network?** I wanted to get a baseline running first, then make one change at a time and see what actually helped. I used **MobileNetV2** with pretrained ImageNet weights, and I replaced the final classification part to predict **38 plant/disease classes**.

I ran the notebook in two modes. **Quick mode** uses a smaller, roughly class-balanced sample so I can check the pipeline in a reasonable amount of time. **Full mode** uses all available images in the dataset split. I am reporting both runs here because their results are quite different, and that difference is important.

## 2. Goal and evaluation metrics

My main metric is **classification accuracy**: the proportion of test images assigned the correct class. I also report **macro F1-score**, which calculates an F1-score for each of the 38 classes and gives them equal weight. This matters because a model can look good overall while struggling with less common diseases.

For this assignment I use **80% held-out test accuracy** and **0.80 macro F1** as working targets for a first useful prototype. These are benchmarks for discussing the results, not claims about field-ready disease diagnosis. I use **validation accuracy to choose the model** and only then evaluate the chosen model on the separate test set. In quick mode I passed both targets; in the full-data experiment I did not.

## 3. Dataset and preparation

I used [`geraldmc/plantvillage-full`](https://huggingface.co/datasets/geraldmc/plantvillage-full), revision `v0.1.0`, loaded through the Hugging Face `datasets` library. It has **54,304 images** across **38 categories** in the version used here. Some classes describe healthy leaves and others specify a disease, for example apple scab, potato late blight, or tomato early blight.

The dataset includes an original test portion, which I kept separate. I divided the remaining training portion into training and validation subsets using `StratifiedGroupKFold` with `leaf_id` as the grouping field. This was an attempt to keep photographs of the same identified leaf from appearing in two subsets. I checked for overlapping leaf IDs after the split. However, the dataset documentation notes that some leaf IDs are incomplete, so I cannot guarantee that all very similar images are separated.

| Data used | Quick mode (`QUICK_START = True`) | Full mode (`QUICK_START = False`) |
| --- | ---: | ---: |
| Training images | 4,540 | 34,741 |
| Validation images | 1,130 | 8,615 |
| Test images | 1,140 | 10,948 |
| Number of classes | 38 | 38 |

In quick mode, I sampled **up to 120 training images, 30 validation images, and 30 test images per class** *after* making the splits. The quick test sample has 30 images per class; the full test set has an uneven number of images in each class. This is one reason the two test scores should not be treated as an identical comparison.

The images are converted to **RGB**, resized to **160 × 160 pixels**, and loaded as `float32`. The model rescales pixel values to the range expected by MobileNetV2. I used **batches of 32** and set the random seed to **42** to make runs more reproducible.

## 4. Model and experiment setup

The main steps in my notebook are:

```text
PlantVillage images and labels
              |
              v
Original training portion -> group-aware train/validation split
Original test portion ------------------------------------+
              |                                           |
              v                                           |
Optional class-balanced sampling (quick mode only)        |
              |                                           |
              v                                           |
Resize + RGB conversion + TensorFlow batches              |
              |                                           |
              v                                           |
Pretrained MobileNetV2 + new 38-class output layer         |
              |                                           |
              v                                           |
Compare models using validation accuracy                   |
              |                                           |
              v                                           |
Select best model -> evaluate on held-out test <-----------+
              |
              v
Save metrics, class report, plots, and wrong predictions
```

I compared three versions of the model:

1. **Frozen model without augmentation:** MobileNetV2 is used as a feature extractor. Its pretrained layers are frozen and only the new classification head is trained.
2. **Frozen model with augmentation:** The architecture and most settings are the same, but training images can be flipped horizontally and rotated a little (`RandomRotation(0.08)`). I wanted to check whether this helps the model recognise leaves in different orientations.
3. **Fine-tuned model:** I started from the stronger frozen version, unfroze the final 20 backbone layers, and kept BatchNormalization layers frozen. I used a lower learning rate so the pretrained weights were changed more carefully.

Other settings in my notebook were:

| Setting | Value |
| --- | --- |
| Backbone | MobileNetV2, ImageNet pretrained, `include_top=False` |
| Classification head | GlobalAveragePooling2D, Dropout(0.25), Dense(38, softmax) |
| Frozen-stage learning rate | `0.0005` (Adam) |
| Fine-tuning learning rate | `0.00001` (Adam) |
| Training epochs | Up to 5 for frozen stage; up to 3 for fine-tuning |
| Early stopping | Monitor `val_loss`, patience 2, restore best weights |
| Loss function | Sparse categorical cross-entropy |
| Training environment | Google Colab; these saved runs reported no GPU available |

I chose the best model based on the validation set, rather than repeatedly looking at the test accuracy during training.

## 5. Results

### Validation results

| Experiment | Quick mode | Full mode |
| --- | ---: | ---: |
| Frozen MobileNetV2, no augmentation | 91.42% | 64.90% |
| Frozen MobileNetV2, with augmentation | 89.38% | 60.72% |
| Fine-tuned MobileNetV2 | **94.07%** | **71.83%** |

**Fine-tuning performed best in both runs.** The extra flips and rotations did not help the frozen model in either of these particular experiments. This does not mean augmentation is always bad, only that these settings did not improve my validation score.

### Held-out test results

| Metric for selected fine-tuned model | Quick mode | Full mode |
| --- | ---: | ---: |
| Test accuracy | **93.33%** | **71.47%** |
| Test macro F1-score | **93.25%** | **66.98%** |
| Number of test images | 1,140 | 10,948 |
| My 80% accuracy / 0.80 F1 targets | Met | Not met |

The **93.33%** score belongs to the **small, class-balanced quick-mode test set**. It is not the accuracy of the model on the full PlantVillage test set. The full-data result was **71.47% accuracy**, with a **66.98% macro F1-score**. I think the full-data result is the more important limitation to report, even though it is lower.

The two modes use different numbers and distributions of images. The full set is also less balanced, and the same short training schedule may not be enough. I cannot conclude from these two runs alone exactly why the scores differ. In the full run, final training accuracy reached around **95.82%**, but validation accuracy was only around **71.83%**, which suggests a large generalisation gap that needs further investigation.

### Training curves

The charts below were exported from the actual Colab results. They show validation accuracy during the frozen and fine-tuning stages.

**Quick mode — validation accuracy:**

![Quick-mode validation accuracy across training epochs](results/quick_mode/validation_accuracy.png)

**Full mode — validation accuracy:**

![Full-mode validation accuracy across training epochs](results/full_mode/validation_accuracy.png)

### Confusion matrices

The darker diagonal squares are the correctly predicted classes. Lighter squares away from the diagonal show misclassifications. The quick-mode matrix is mainly concentrated on the diagonal, while the full-mode matrix has more visible confusion, particularly among tomato classes.

**Quick-mode confusion matrix:**

![Quick-mode confusion matrix for 38 plant and disease classes](results/quick_mode/confusion_matrix.png)

**Full-mode confusion matrix:**

![Full-mode confusion matrix for 38 plant and disease classes](results/full_mode/confusion_matrix.png)

### Examples of mistakes

I also saved example images where the predicted label did not match the true label. These are useful because a single accuracy value cannot show what the model is confusing.

**Quick-mode incorrect predictions:**

![Examples of incorrect quick-mode leaf classifications](results/quick_mode/wrong_predictions.png)

**Full-mode incorrect predictions:**

![Examples of incorrect full-mode leaf classifications](results/full_mode/wrong_predictions.png)

## 6. Which classes were difficult?

For the **quick-mode run**, the lowest class F1-scores included tomato early blight (**0.66**) and tomato Septoria leaf spot (**0.72**), with 30 test images for each class. This means that even when the overall result looked good, these diseases were still being mixed up with others.

The **full-data run** had more serious errors. Some examples from its class report were:

| Class | Full-mode F1-score | Test images |
| --- | ---: | ---: |
| Potato — healthy | 0.00 | 32 |
| Tomato — target spot | 0.02 | 281 |
| Tomato — early blight | 0.05 | 200 |
| Tomato — two-spotted spider mites | 0.12 | 336 |
| Tomato — bacterial spot | 0.18 | 424 |

These numbers explain why **macro F1** is useful. A reasonable total accuracy can hide classes that the model hardly recognises. The original, full classification reports are saved in [`results/quick_mode/classification_report.txt`](results/quick_mode/classification_report.txt) and [`results/full_mode/classification_report.txt`](results/full_mode/classification_report.txt).

## 7. Checks and testing

Before training I added checks in the notebook to catch basic data problems. The executed notebook printed that the image/label checks passed. The checks cover whether images have the expected **160 × 160 × 3** shape, whether label IDs are within **0–37**, and whether the number of classes is **38**. Other assertions check that the recorded leaf IDs do not overlap across splits and that the number of true labels, predicted labels and test images agrees.

I also included small reproducible tests in [`tests/test_pipeline_checks.py`](tests/test_pipeline_checks.py). They check the expected RGB resizing and prediction-index behaviour using synthetic inputs, and they check that the **two saved result reports are internally consistent**, with 38 classes and the right test totals. The tests do **not** retrain MobileNetV2 and they are not a substitute for testing on new farm images.

To run these lightweight tests from the `Assignment2` directory:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

I ran the packaged tests against these saved files: **6 tests ran and all 6 passed**. The notebook's own assertions and these artifact checks are intended as small sanity tests, not as proof that the model is reliable for agricultural use.

## 8. Time spent and computing difficulties

The full experiment was slow on the available Colab CPU. I measured the runtime of the data-preparation step and each training stage in the notebook using `time.perf_counter()`:

| Measured stage | Quick mode | Full mode |
| --- | ---: | ---: |
| Download/preparation/splitting step | 2 min 30 sec | 2 min 10 sec |
| Frozen model without augmentation | 12 min 50 sec | 1 hr 43 min 29 sec |
| Frozen model with augmentation | 13 min 7 sec | 1 hr 49 min 8 sec |
| Fine-tuning | 9 min 28 sec | 1 hr 10 min 53 sec |
| **Total model-training time** | **about 35 min 25 sec** | **about 4 hr 43 min 30 sec** |

These are **measured computer execution times**, not the total number of hours I personally spent reading, coding, debugging or writing. I kept a [`time_log.csv`](time_log.csv) based on the work breakdown I proposed in Assignment 1; the actual human-work hours need to be filled in from my own records rather than guessed. Download and processing speeds can also change depending on the Colab session.

Some problems I faced during the assignment were:

- **Running time:** Training several versions without a GPU took hours in full mode, so I first used quick mode to make sure the complete workflow worked.
- **Working with 38 classes:** It was harder to inspect the predictions than with a small dataset. The class report and confusion matrix helped me see which categories caused problems.
- **Splitting related images:** I used `leaf_id` grouping where possible, but incomplete identifiers mean the risk of closely related photos across splits is not completely solved.
- **The full-data accuracy was unexpectedly low:** Fine-tuning helped, but the result was still much worse than quick mode. It showed me why a good small-sample score should not be presented as the final result.
- **Augmentation did not automatically help:** My first idea was that random flips and rotations would always improve the model, but the validation results did not support that for this setup.

## 9. What I learned and what I would do next

This assignment helped me understand transfer learning more clearly. I learned that freezing a pretrained network is a useful starting point, while fine-tuning some of its later layers can improve results. I also learned why I should keep training, validation and test data separate. Validation accuracy is useful for choosing between models, but the test set gives a more independent check of the selected model.

The biggest lesson for me was that **one high accuracy figure is not enough**. When I examined the F1-scores for individual diseases, some classes were much harder than others. I also saw that results from a class-balanced quick sample cannot replace a proper full-data evaluation.

If I had more time, I would try class weighting or a balanced sampling strategy for the full training data, train longer while monitoring validation loss, inspect the most confused tomato classes, and test a different augmentation strength. I would also evaluate photographs taken in real outdoor conditions. These are **possible next experiments**, not improvements already completed.

I used an LLM at a few points as help with understanding some TensorFlow/Keras code, checking possible debugging approaches, and improving the wording of this documentation. I checked the numerical results against the actual Colab outputs and saved result files.

## 10. How to reproduce the experiment

1. Open the PlantVillage `.ipynb` notebook in **Google Colab**. Keep the separately executed quick-mode and full-mode notebooks in this folder if you want to show both runs on GitHub.
2. Install the packages using the notebook's first cell, or install [`requirements.txt`](requirements.txt) in a Python environment. The Colab run used TensorFlow **2.21.0**. Python **3.11** is a reasonable local choice; the exact Python minor version of the saved Colab session was not recorded.
3. In the settings section, set `QUICK_START = True` to run a smaller class-balanced sample, or `QUICK_START = False` to use all available images. **Rerun all cells from the top after changing this setting.**
4. Use **Runtime → Run all**. The first run downloads the dataset and MobileNetV2 pretrained weights, so an internet connection is required. A GPU is recommended for the full mode, but the reported runs were on CPU.
5. The notebook evaluates the best model on the held-out test images and writes `metrics.json`, `classification_report.txt`, `validation_accuracy.png`, `confusion_matrix.png` and `wrong_predictions.png` to `plantvillage_results/`. It saves the selected Keras model separately as `plantvillage_improved_model.keras` and can export the result folder as a ZIP.
6. Compare outputs only within the same run. Do not mix the figures or metrics of quick and full mode. The copied evidence in this repository is labelled accordingly.

The saved Keras model and the complete dataset are not included in this GitHub documentation because they can be large. The result files here are small enough to keep as evidence. This assignment focuses on the classification pipeline and evaluation, not on a deployed disease-diagnosis app.

## 11. Repository files

```text
Assignment2/
├── README.md
├── requirements.txt
├── time_log.csv
├── tests/
│   └── test_pipeline_checks.py
├── results/
│   ├── quick_mode/
│   │   ├── metrics.json
│   │   ├── classification_report.txt
│   │   ├── validation_accuracy.png
│   │   ├── confusion_matrix.png
│   │   └── wrong_predictions.png
│   └── full_mode/
│       ├── metrics.json
│       ├── classification_report.txt
│       ├── validation_accuracy.png
│       ├── confusion_matrix.png
│       └── wrong_predictions.png
└── [PlantVillage experiment notebook(s), uploaded separately]
```

The [quick-mode metrics](results/quick_mode/metrics.json) and [full-mode metrics](results/full_mode/metrics.json) contain the exact recorded image counts, validation results, training times, and test results. The notebooks contain the main model-training code and all execution steps.

## 12. References

- PlantVillage dataset used in this experiment: [`geraldmc/plantvillage-full`](https://huggingface.co/datasets/geraldmc/plantvillage-full), revision `v0.1.0`.
- Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). [Using Deep Learning for Image-Based Plant Disease Detection](https://doi.org/10.3389/fpls.2016.01419). *Frontiers in Plant Science*.
- Too, E. C., Yujian, L., Njuki, S., & Yingchun, L. (2019). [A Comparative Study of Fine-Tuning Deep Learning Models for Plant Disease Identification](https://doi.org/10.1016/j.compag.2018.03.032). *Computers and Electronics in Agriculture*.

---

This is a course experiment. The model was tested on PlantVillage data and should **not** be treated as a reliable diagnosis for plants in real growing conditions without further testing.
