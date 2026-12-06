# Advnace-ML---Project

Knowledge Distillation on EuroSAT

Does a student model repeat its teacher's mistakes? In this Advanced Machine Learning project, we study how blur and noise affect models trained on satellite images.

## Models

- **Teacher** — A large model trained on the EuroSAT images and their labels.
- **Baseline student** — A smaller model trained on the same images and labels.
- **Distilled student** — A model with the same architecture as the baseline student. It learns from both the labels and the probabilities the teacher assigns to each class.

## Experiment

We will evaluate all three models on the same test images. We will first use the original images, then test blur and noise separately at several levels.

We will measure each model's accuracy and look more closely at images that all three models originally classified correctly. When blur or noise causes the teacher to predict the wrong class, we will compare how often each student predicts that same class. This will help us understand how well the distilled student maintains its accuracy and when it repeats the teacher's mistakes.
