# Plant Disease Detection Using Deep Learning

**Course:** Applied Deep Learning  
**Assignment:** 1 – Initiate  
**Matriculation Number:** 12618839  
**Student Name:** Mohab Osama Hassan Hassanin Eldemery  
**Project Type:** Bring your own method

*Updated after receiving feedback on Assignment 1.*

## 1. Project Overview

For this project, I want to build a deep learning model that can recognize plant diseases from pictures of leaves.

The idea is to give the model an image of a plant leaf and let it predict whether the leaf is healthy or affected by a particular disease.

I chose this topic because I am interested in understanding how deep learning can be used to solve problems using images.

Since I am still learning deep learning, I also want to use this project to understand how neural networks are trained, tested, and improved.

The project is mainly for learning and demonstration purposes, not for providing professional agricultural diagnoses.

## 2. Project Type

I selected **Bring your own method**.

My plan is to use an existing dataset and experiment with different image classification models.

I want to start with a simple Convolutional Neural Network (CNN) and then compare it with a pretrained model called MobileNetV2.

The main purpose is to understand whether using knowledge from a pretrained model can give better results than training a smaller network from the beginning.

## 3. Related Scientific Papers

I selected two papers related to plant disease detection and deep learning.

**Paper 1:**

Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection.*

https://doi.org/10.3389/fpls.2016.01419

This paper explains how convolutional neural networks can be used to recognize plant diseases from leaf images. It helped me understand the main idea behind my project.

**Paper 2:**

Too, E. C., Yujian, L., Njuki, S., & Yingchun, L. (2019). *A Comparative Study of Fine-Tuning Deep Learning Models for Plant Disease Identification.*

https://doi.org/10.1016/j.compag.2018.03.032

This paper compares different pretrained deep learning models for plant disease classification. It is useful for understanding transfer learning and fine-tuning.

## 4. Dataset

My original dataset choice was **PlantVillage**.

It contains images of healthy and diseased plant leaves. The TensorFlow Datasets version has 54,303 images divided into 38 categories.

Dataset source:

https://www.tensorflow.org/datasets/catalog/plant_village

After starting the implementation, I found that working with 38 classes was quite complicated for my first deep learning project.

For this reason, I decided to begin with a smaller dataset called **Beans**, which contains three classes:

- Healthy
- Bean rust
- Angular leaf spot

Using a smaller dataset helped me understand image preprocessing, training, validation, and testing before returning to PlantVillage.

This change does not affect the main goal of the project, which is plant disease classification.

## 5. Planned Approach

After reviewing the feedback on my original proposal, I made my model plan more specific.

### Step 1: Prepare the dataset

I will inspect the images and labels, resize the pictures to 160 × 160 pixels, and prepare separate training, validation, and test datasets.

Training images are used to teach the model. Validation images help compare different settings, while test images are used for the final evaluation.

### Step 2: Train a basic CNN

I will first build a small CNN using TensorFlow and Keras.

This will be my baseline model, which means it gives me a starting result that I can compare with other approaches.

### Step 3: Use MobileNetV2

I chose MobileNetV2 because it is a relatively lightweight image classification architecture and can use weights pretrained on ImageNet.

Instead of training the entire network from the beginning, I will freeze the pretrained layers and train a new classification layer for my plant disease categories.

I want to see whether transfer learning gives better results than my basic CNN.

### Step 4: Improve the model

I plan to experiment with:

- Data augmentation, such as flipping and rotating training images.
- Fine-tuning some of the final MobileNetV2 layers.
- Using a smaller learning rate during fine-tuning.
- Comparing results before and after the changes.

For fine-tuning, my proposed experiment is to unfreeze the last 20 backbone layers while keeping BatchNormalization layers frozen.

The purpose is to see whether adapting part of the pretrained model improves its predictions.

### Step 5: Evaluate the results

I will compare the models using accuracy and macro F1-score.

I will also use a confusion matrix to understand which diseases are difficult for the model to recognize.

My initial accuracy target is at least 80% on the test dataset.

I understand that high accuracy on the dataset does not necessarily mean the model will work equally well on photographs taken in different real-world conditions.

### Step 6: Build a simple demonstration

For Assignment 3, I plan to create a simple application where a user can upload a plant leaf image and see the predicted category.

## 6. Tools and Technologies

The main tools planned for this project are:

- **Python:** For programming.
- **Google Colab:** For writing and running the experiments.
- **TensorFlow and Keras:** For building and training neural networks.
- **NumPy:** For working with numerical data.
- **Matplotlib:** For displaying graphs and results.
- **Scikit-learn:** For evaluation metrics.
- **GitHub:** For storing the project files and documenting progress.

I chose Google Colab because it allows me to work with Python notebooks without having to configure a complete deep learning environment on my own computer.

## 7. Work Breakdown and Time Estimates

These were my initial estimates for the complete project.

| Task | Estimated Hours |
|---|---:|
| Literature review and project planning | 5 |
| Dataset acquisition and preprocessing | 7 |
| Model design and implementation | 8 |
| Model training | 10 |
| Fine-tuning, experiments, and evaluation | 10 |
| Demo application | 7 |
| Final report | 5 |
| Presentation preparation | 3 |
| **Total** | **55** |

These are estimated hours, not the actual time spent. Actual working hours will be recorded separately during implementation.

## 8. Expected Deliverables

**Assignment 1 – Initiate**

Project proposal, selected dataset, scientific references, planned approach, and estimated working hours.

**Assignment 2 – Implementation**

Working Python notebook, trained models, experiments, testing, evaluation results, and documentation of any changes to the original plan.

**Assignment 3 – Final Project**

A simple demonstration application, final report, and presentation.

## 9. Changes After the Initial Proposal

My first proposal did not clearly explain the exact model architecture or the changes I intended to make.

After receiving feedback, I reviewed the project plan and decided to focus on comparing a basic CNN with MobileNetV2 and experimenting with fine-tuning.

I also decided to start with the smaller Beans dataset before returning to PlantVillage.

The main objective has stayed the same, but the implementation plan is now more specific.

The experiments and their actual results are documented separately in Assignment 2.
