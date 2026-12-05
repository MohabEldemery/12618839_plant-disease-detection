# Plant Disease Detection Using Deep Learning

**Applied Deep Learning -**  
**Student:** Mohab Osama Hassan Hassanin Eldemery  
**Matriculation number:** 12618839

## Project overview

For this project, I wanted to learn how deep learning can be used to recognise plant diseases from pictures of leaves. The idea is quite simple: give a model a leaf photo and let it predict which plant and disease category the photo belongs to, or whether the leaf is healthy.

I chose this topic because it is a practical example of image classification. It also gave me a chance to work with real image datasets instead of only following small tutorials. The project is for learning Deep-Learning concept from scratch.

## How I started

In **Assignment 1**, I wrote my proposal, looked at related research, chose the project type *Bring your own method*, and planned how to approach the problem.

For **Assignment 2**, I first practised on the smaller **Beans dataset**. It has only three classes: healthy leaves, bean rust and angular leaf spot. I used it to understand how images and labels are loaded, what a basic CNN does, and why training, validation and test data should be separate. I then moved to **PlantVillage**, which was the main part of the assignment and includes **38 plant/disease categories**.

These are two examples of leaves from the datasets I worked with (not model predictions):


<table>
  <tr>
    <td align="center">
      <img width="256" height="255" alt="bean_rust_example (1)" src="https://github.com/user-attachments/assets/faa7192c-bff1-4320-b2fe-3b09ba58827f" />
    </td>
    <td align="center">
      <img width="257" height="256" alt="apple_scab_example" src="https://github.com/user-attachments/assets/b546b069-bfc6-4f79-9d1a-d0b929d81ab2" />
    </td>
  </tr>
  <tr>
    <td align="center">Beans: bean rust</td>
    <td align="center">PlantVillage: apple scab</td>
  </tr>
</table>


## What I built

I used **Python in Google Colab**, mainly with **TensorFlow/Keras**, and used scikit-learn and Matplotlib to check the predictions and prepare figures.

My general workflow was:

1. Load the leaf images and their class labels.
2. Check some sample pictures, resize the images to **160 × 160 pixels**, and prepare batches.
3. Keep separate training, validation and test data. For PlantVillage, I also grouped photos by leaf ID where available to reduce overlap between the splits.
4. Train a model and use validation data to compare different choices.
5. Evaluate the selected model on the held-out test data and inspect its mistakes.

For Beans, I tried a simple **convolutional neural network (CNN)** and explored a pretrained model. For PlantVillage, I focused on **MobileNetV2**, a pretrained image classification network. I compared a version with its feature extractor frozen, a version with random flips and rotations during training, and a fine-tuned version where some later layers could learn from the leaf images.

I also made the PlantVillage notebook work in two modes using the `QUICK_START` setting. **Quick mode** uses a smaller, class-balanced sample so I could check the code more easily. **Full mode** uses the available dataset splits and takes longer to run. The detailed explanation and saved evaluations are in Assignment 2 rather than on this main page.

## Difficulties and what I learned

The biggest difficulty for me was that I had no previous knowledge of deep learning. I first started with a small dataset called Beans, which helped me understand the basics of image classification. After that, I moved to the PlantVillage dataset, which was more challenging because it had 38 categories compared to only three in Beans. It became harder for me to understand which diseases the model was confusing. Looking at individual predictions and the confusion matrix helped me understand the mistakes better than just looking at the overall accuracy.

Training time was another problem, especially when I ran the larger experiment. Starting with smaller runs helped me find mistakes in the code before committing to longer training sessions. I also realised that **image augmentation is not guaranteed to improve a model**, so it needs to be tested rather than assumed.

This work helped me understand the difference between training a CNN from scratch, using **transfer learning**, and **fine-tuning** a pretrained model. I also learned why it matters to select a model using validation data and keep the test set for a final check. I sometimes used an LLM to help explain unfamiliar code, investigate errors and improve the written documentation, but I checked the methods and recorded outputs in my notebooks.

## Repository contents

- [Assignment 1](Assignment1/README.md) — my proposal, research references and original plan.
- [Assignment 2](Assignment2/README.md) — the implementation, model choices, evaluation and discussion.
- [Beans notebook](Assignment2/Beans_Disease_Detection.ipynb) — my first experiments on a smaller dataset.
- [PlantVillage notebook_Full_Mode](Assignment2/PlantVillage_Full_Mode.ipynb) — the main MobileNetV2 workflow.
- [PlantVillage notebook_Quick_Mode](Assignment2/PlantVillage_Quick_Mode.ipynb) — the main MobileNetV2 workflow.

- [Saved experiment files](Assignment2/Results/README.md) — reports and figures from the recorded runs.

To try the PlantVillage experiment, open its notebook in Google Colab, choose `QUICK_START = True` or `False` in the settings cell, and run the notebook from the top. It needs an internet connection to download the dataset and pretrained weights. The full run is more demanding, so a GPU is useful if one is available.

## What I would like to do next

I am excited to move on to Part 3, where I plan to turn my trained model into a simple application that allows users to upload a leaf image and get a disease prediction. I look forward to learning how to build the application and testing the model with real-world photos to see how well it performs outside the PlantVillage dataset.
