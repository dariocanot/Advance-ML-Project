# Project guide: what we did, why, and what it means

This guide explains the whole project, including your partner's part. Read sections 1 to 3 for the main story. Use the rest when you need details, code or answers for the presentation.

**Contents**

1. [The project in one minute](#1-the-project-in-one-minute)
2. [The ideas you need](#2-the-ideas-you-need)
3. [How we measure the error](#3-how-we-measure-the-error)
4. [Data, baseline and teacher (your partner's part)](#4-data-baseline-and-teacher-your-partners-part)
5. [Training the distilled student](#5-training-the-distilled-student)
6. [First results: clean images and blur](#6-first-results-clean-images-and-blur)
7. [The main experiment: blended images](#7-the-main-experiment-blended-images)
8. [Step 1: is it just luck?](#8-step-1-is-it-just-luck)
9. [Step 2: did we choose bad KD settings?](#9-step-2-did-we-choose-bad-kd-settings)
10. [Step 3: what if the teacher has seen blends?](#10-step-3-what-if-the-teacher-has-seen-blends)
11. [The complete picture](#11-the-complete-picture)
12. [How to read the statistics](#12-how-to-read-the-statistics)
13. [Limitations](#13-limitations)
14. [Questions you may be asked](#14-questions-you-may-be-asked)
15. [Where everything is](#15-where-everything-is)

---

## 1. The project in one minute

We have small satellite photos, and each one belongs to one of 10 classes (forest, river, highway and so on). We train a small network, the **student**, in two ways:

- **Baseline student:** learns only from the correct labels.
- **Distilled student:** learns from the correct labels and also from the predictions of a bigger, better network, the **teacher**. This is called knowledge distillation (KD).

Then we blend two photos, for example 70% forest and 30% river, and look at the probabilities each student gives. Ideally it would say "70% forest, 30% river".

**Question:** does the distilled student predict those proportions better than the baseline?

**Answer:** no. With the settings we fixed in advance, it is worse in all 5 repetitions, although the evidence is just short of the usual significance threshold. It is worse because it is **too sure of itself**. Once we correct each model's confidence, the two students are equally good.

Three follow-up steps made the answer stronger:

| Step | Question | Result |
|---|---|---|
| 1 | Was it luck? | No: the direction is the same in 5 out of 5 training seeds. |
| 2 | Were our KD settings bad? | Partly: better settings remove the overconfidence, but KD still does not clearly beat the baseline. |
| 3 | Does a teacher trained on blends help? | Mostly by making the student less confident. To really get better at blends, the student itself must train on blends. |

## 2. The ideas you need

**Logits and softmax.** A network outputs 10 raw scores, called logits. The softmax turns them into 10 probabilities that add up to 1.

**Hard and soft labels.** A hard label says "this is a river" and nothing else. A teacher's prediction is a soft label, such as "85% river, 12% highway, 3% other". It also tells the student that this river looks a bit like a highway. KD tries to pass on that extra information.

**Temperature.** Dividing the logits by a number T before the softmax changes how sharp the probabilities are. T above 1 makes them flatter, and T below 1 makes them sharper.

> **Careful: "temperature" has two different uses in this project.**
>
> - The **distillation temperature** (T = 10 or T = 1) is a *training* setting. It softens the teacher's and the student's predictions inside the KD loss.
> - The **fitted temperature** (for example 1.54) is a *measurement* made after training. It says how much a model's confidence must be corrected. Above 1 means overconfident, below 1 means under-confident, and 1 means about right.

**Calibration.** A model is well calibrated if, when it says "90% sure", it is right about 90% of the time. **ECE** measures the gap between confidence and accuracy, so lower is better.

**Temperature scaling.** We fix a model's confidence by dividing all its logits by its fitted temperature. The predicted class never changes, only how sure the model is. We fit this number on clean validation images, never on test images or blends.

**MixUp.** We blend two images pixel by pixel: `blend = λ · image A + (1 − λ) · image B`. With λ = 0.7, the target is 70% class A and 30% class B. MixUp is usually a training trick. In our main experiment we use it only as a **test**.

**Seed.** Training involves randomness: the starting weights, the order of the images and the random flips. The seed fixes that randomness. Training with several seeds shows whether a result is stable.

## 3. How we measure the error

The main metric is the **Brier score**: for each of the 10 classes, take (predicted probability − target)², then add them up. It is 0 for a perfect prediction, and lower is better.

Example with a 50/50 blend of forest and river:

| The model predicts | Brier score |
|---|---|
| 50% forest, 50% river | 0 |
| 95% forest, 5% river | 0.45² + 0.45² = 0.405 |
| 10% for every class (it knows nothing) | 2 × 0.4² + 8 × 0.1² = 0.40 |
| 100% highway (wrong and sure) | 0.5² + 0.5² + 1² = 1.5 |

The third row matters. **On 50/50 blends, a model that knows nothing scores 0.40, better than our baseline (0.58) and our teacher (0.54).** Being unsure is rewarded, so a low score alone does not prove that a model understands the blend. That is why we also report:

- **Scaled Brier:** the same score after temperature scaling. It compares the models after correcting each one's overall confidence.
- **Pair mass:** how much probability goes to the two correct classes together. A model that just spreads its probability has a low pair mass.
- **Predicted share:** of the probability given to the two correct classes, the part given to class A. For a 50/50 blend it should be 0.5.

Code: [brier_score](src/evaluation.py#L47), [pair_mass](src/evaluation.py#L65), [predicted_share](src/evaluation.py#L71), [expected_calibration_error](src/evaluation.py#L102), [fit_temperature](src/evaluation.py#L135).

## 4. Data, baseline and teacher (your partner's part)

### Notebook 01: the data

[01_Dataset.ipynb](notebooks/01_Dataset.ipynb) downloads EuroSAT: 27,000 RGB photos of 64×64 pixels in 10 classes. It divides them once and saves the division to a file:

| Part | Images | Used for |
|---|---|---|
| Training | 18,900 | Learning the weights |
| Validation | 4,050 | Every choice: best epoch, settings, fitted temperature |
| Test | 4,050 | Final results only |

Every notebook after that uses the same file. [load_data](src/utils.py#L57) checks that the files, labels and division have not changed. Training images also get random 90° rotations and horizontal flips ([get_transform](src/utils.py#L46)), because a satellite photo has no natural "up".

### Notebook 02: the baseline student

[02_Baseline_Student.ipynb](notebooks/02_Baseline_Student.ipynb) trains [BasicCNN](src/models.py#L6), a small network with 3 convolution layers and 353,226 parameters.

- It starts from random weights and trains for up to 20 epochs with the settings in [STUDENT_CONFIG](src/utils.py#L96).
- The training loop is [train_model](src/training.py#L98). It keeps the epoch with the best validation accuracy and stops after 5 epochs without improvement.
- Result: **94.72%** validation accuracy.

### Notebook 03: the teacher

[03_Teacher.ipynb](notebooks/03_Teacher.ipynb) uses ResNet-18, about 32 times bigger than the student (11.2 million parameters). It was already trained on ImageNet, a huge collection of everyday photos.

- The first layers stay frozen, because they detect general things such as edges and textures. Only the later layers are adapted to EuroSAT ([build_teacher](src/models.py#L38)).
- Result: **97.85%** validation accuracy, about 3 points better than the student. A teacher should know more than its student, so this is what we need.

## 5. Training the distilled student

Notebook: [04_Knowledge_Distillation.ipynb](notebooks/04_Knowledge_Distillation.ipynb).

Each training image goes through both the teacher and the student. The student minimises:

```
loss = (1 − α) · [error against the correct label]
     +    α    · T² · [difference from the teacher's soft prediction]
```

- **α** says how much the student listens to the teacher. We used 0.5, half and half.
- **T** softens both predictions. We used 10.
- **T²** keeps the teacher's part from becoming too weak when T is large.

Both values come from Practical 5 and were fixed before seeing any result. In the code, the KD part of the loss is [distillation_loss](src/training.py#L210), the two parts are combined in [training.py line 260](src/training.py#L260), and the full loop is [train_distillation](src/training.py#L218).

**What makes the comparison fair.** The two students have the same architecture, starting weights, image order, random flips and training settings. **Only the loss is different**, so a difference between them comes from distillation. The teacher never changes while the student trains, and the notebook checks this.

Result: **94.96%** validation accuracy (baseline 94.72%).

## 6. First results: clean images and blur

Notebook: [05_Robustness_Evaluation.ipynb](notebooks/05_Robustness_Evaluation.ipynb). This is the first time the test images are used. These are the results for the first pair of students:

| | Baseline | Distilled | Teacher |
|---|---|---|---|
| Clean test accuracy | 94.4% | 95.0% | 96.9% |
| ECE (lower is better) | 0.010 | 0.031 | 0.012 |

- The small accuracy gain is not statistically significant (p = 0.14).
- The distilled student's calibration error is about three times larger. **This is the first sign of the overconfidence that explains the main result.**

**Blur** is a secondary experiment. We blur the test images with increasing strength σ ([gaussian_blur](src/corruptions.py#L17)). Over the five seeds trained later, the distilled student is less accurate than the baseline at medium blur: 43.6% against 49.4% at σ = 1. So KD did not make the student more robust to blur.

## 7. The main experiment: blended images

Notebook: [05b_MixUp_Evaluation.ipynb](notebooks/05b_MixUp_Evaluation.ipynb).

1. Each of the 4,050 test images gets a random partner from a **different class** ([mixup_pairs](src/corruptions.py#L29)).
2. Each pair is blended with λ = 0.5, 0.6, 0.7, 0.8 and 0.9 ([mixup](src/corruptions.py#L41)). λ = 1 is the clean image, used as a check.
3. Every model sees exactly the same blends, so we compare the models blend by blend.

Brier score for 50/50 blends, first pair of students:

| | Normal | After temperature scaling |
|---|---|---|
| Teacher | 0.544 | 0.512 |
| Baseline | 0.555 | 0.543 |
| Distilled | **0.637** | 0.561 |

What we learned:

- **The distilled student is worse at every blend strength.** The gap is 0.082 at λ = 0.5 and shrinks to 0.009 at λ = 0.9.
- **Most of the gap is overconfidence.** After scaling, the gap at λ = 0.5 falls from 0.082 to 0.018.
- **No model really predicts proportions.** Shown a 50/50 blend, they usually choose one of the two classes and ignore the other. The predicted share is between 0.25 and 0.75 for only 7% to 11% of the blends. A likely reason is that they were trained on images with a single answer, so they look for a single answer.

## 8. Step 1: is it just luck?

Notebooks: [04b_Seed_Replicates.ipynb](notebooks/04b_Seed_Replicates.ipynb) (training) and [05c_Seed_Evaluation.ipynb](notebooks/05c_Seed_Evaluation.ipynb) (test).

**Why.** So far we had one student of each type, and one unlucky training run could explain the result. So we trained four more pairs, giving five seeds in total. Within each pair, both students share the same starting weights and image order.

![Main result](results/report_main_question.png)

*The line is the average of 5 seeds, the band shows the lowest and highest seed, and the dotted line is the "knows nothing" model.*

At λ = 0.5:

| | Baseline | Distilled | Difference (95% interval) | Distilled worse in |
|---|---|---|---|---|
| Normal | 0.578 | 0.653 | +0.076 [0.020, 0.131] | 5 of 5 seeds |
| After scaling | 0.568 | 0.572 | +0.004 [−0.048, 0.056] | 3 of 5 seeds |

- The direction is stable, so it was not one unlucky run.
- The fitted temperature is 1.51 to 1.58 for every distilled student and 0.96 to 1.09 for every baseline. The overconfidence is systematic.
- After scaling, the average difference is close to zero.
- **Be careful with the wording.** After correcting for testing five values of λ, p = 0.079, which is above 0.05. Say "consistently worse, with marginal statistical evidence", not "significantly worse".

## 9. Step 2: did we choose bad KD settings?

Notebooks: [04c_Hyperparameter_Sweep.ipynb](notebooks/04c_Hyperparameter_Sweep.ipynb) (training and choice) and [05d_Tuned_Evaluation.ipynb](notebooks/05d_Tuned_Evaluation.ipynb) (test).

**Why.** T = 10 and α = 0.5 were never tuned. But tuning only KD would be unfair, because KD would get more attempts than the baseline. So the hard-label side gets its own setting to tune: **label smoothing**.

**Label smoothing** with strength ε replaces "100% river" with "a bit less than 100% river, and a little for every class". It is the same as KD from a teacher that knows nothing and always answers 10% for each class ([UniformTeacher](src/models.py#L53); notebook 04c checks this). That makes it a good comparison: both methods use soft labels, but only KD's soft labels contain real knowledge.

Each method got 8 settings ([KD_GRID](src/utils.py#L103) and [LS_GRID](src/utils.py#L104)). We chose the best one by its MixUp error on **validation** images, trained it with 5 seeds, and only then used the test set. The winners were **KD with T = 1, α = 0.9** and **label smoothing with ε = 0.3**.

Test results at λ = 0.5:

| Model | Fitted temperature | Normal Brier | Scaled Brier | Pair mass |
|---|---|---|---|---|
| Baseline | 1.05 | 0.578 | 0.568 | 0.65 |
| Original KD (T = 10) | 1.54 | 0.653 | 0.572 | 0.69 |
| Tuned KD (T = 1) | 0.96 | 0.544 | 0.553 | 0.66 |
| Tuned label smoothing | 0.46 | 0.368 | 0.624 | 0.49 |

- **The overconfidence came from T = 10, not from KD itself.** With T = 1, the student is well calibrated and clearly better than the original KD student (p = 0.032).
- **Tuned KD still does not clearly beat the baseline.** It is better in all 5 seeds, but by a small amount (0.033) that is not significant.
- **Label smoothing wins the normal score by being unsure.** It spreads its probability over all classes, and only 49% goes to the two correct ones. After scaling, tuned KD is better in all 5 seeds (p = 0.071, so again marginal).

The lesson is that the normal Brier score partly measures confidence. This is a limitation of our own choice rule, because it favours unsure models.

## 10. Step 3: what if the teacher has seen blends?

Notebooks: [04d_MixUp_Training.ipynb](notebooks/04d_MixUp_Training.ipynb) (training) and [05e_MixUp_Training_Evaluation.ipynb](notebooks/05e_MixUp_Training_Evaluation.ipynb) (test).

**Why.** Our teacher never saw a blend, so perhaps it had nothing useful to teach about them. This step is an **extension**: it is the only place where we *train* with MixUp. We trained:

- **A MixUp teacher:** the same recipe as notebook 03, but trained on blends.
- **KD from the MixUp teacher** (5 seeds): the student sees only clean images and learns about blends only through the teacher. It uses the same settings as tuned KD, so only the teacher is different.
- **A MixUp student** (5 seeds): the student itself trains on blends. It is our reference for what the small network can do when it practises the task directly.

The training loop is [train_mixup](src/training.py#L346), and the blending is in [mixup_batch](src/training.py#L339).

Test results at λ = 0.5:

| Model | Normal Brier | Scaled Brier | Shares between 0.25 and 0.75 |
|---|---|---|---|
| Baseline | 0.578 | 0.568 | 11% |
| Tuned KD | 0.544 | 0.553 | 13% |
| KD from the MixUp teacher | 0.430 | 0.550 | 22% |
| MixUp student | 0.314 | 0.425 | 31% |
| MixUp teacher | 0.312 | 0.424 | 22% |

- **The MixUp teacher is better at blends**, even after scaling (0.424 against 0.512 for the original teacher).
- **Its student inherits mostly the lower confidence.** It looks much better at first (0.430 against 0.544, p = 0.002), but after scaling it equals tuned KD (0.550 against 0.553).
- **Seeing blends yourself is what works.** The MixUp student is the only student with a clear advantage over the baseline after scaling (−0.143, p < 0.001). The price is a slightly lower average clean accuracy (93.6% against 94.2%).

An analogy: the teacher learned to be careful and passed on the habit of being careful, but not the skill of reading a blend.

## 11. The complete picture

Notebook: [06_Results_Analysis.ipynb](notebooks/06_Results_Analysis.ipynb). It puts all the models together and recalculates the results from the saved predictions. They match the tables of 05c, 05d and 05e.

![Confidence and error](results/report_confidence.png)

**This is the best figure for explaining the project.** Each point is one trained model.

- **Left, normal score:** the more confident a student is on clean images, the larger its error on blends. The rank correlation is 0.91, where 1 would be a perfect match.
- **Right, after scaling:** the relation disappears (0.00). Most students end up at a similar level, label smoothing becomes the worst, and only the models trained on blends stay clearly lower.

![All comparisons](results/report_comparisons.png)

*Each row compares two models. A point to the left of zero means that the first model is better. A filled point means that the interval does not include zero.*

**The final message, in three sentences:**

1. Distillation did not clearly help the student predict mixing proportions; with our original settings it was worse, because the student became overconfident.
2. Most differences between the models are differences in confidence, not in understanding blends.
3. The only thing that clearly improved the predictions after correcting confidence was training on blends.

## 12. How to read the statistics

- **Paired comparison.** We compare models on the same blends, or at the same seed, and look at the differences. This removes a lot of noise.
- **95% interval.** The range of plausible values for the difference. If it contains 0, "no difference" is still possible. Over seeds, it comes from [seed_summary](src/evaluation.py#L192).
- **p-value.** How surprising the result would be if there were no real difference. Below 0.05 is the usual threshold.
- **Holm correction.** We test five values of λ, so we have five chances to find something by luck. Holm makes the p-values stricter to compensate ([holm](src/evaluation.py#L180)). In sections 8 to 10, the p-values include this correction.
- **Bootstrap.** We resample the test images many times to see how much a result depends on which images we had ([paired_bootstrap](src/evaluation.py#L156)). It measures image luck, while the seeds measure training luck.
- **"5 of 5 seeds".** With only five seeds this is useful but limited evidence. An interval can include zero even when all five agree, as with tuned KD against the baseline.

## 13. Limitations

Say these openly in the report:

- There is only one teacher of each type, so we do not know how much the results depend on the teacher.
- Five seeds are few, so small differences are hard to confirm.
- The normal Brier score rewards unsure models on balanced blends, as the "knows nothing" example shows.
- The settings in step 2 were chosen with a single seed.
- A pixel blend is artificial. It is not the same as a real photo that contains 70% forest and 30% river.
- The MixUp student trained on the same kind of images as the test blends, so it is a best-case reference, not a fair rival to KD.
- The split is random by image, so neighbouring places may appear in both training and test.
- The first baseline was trained on your partner's RTX 4060 and the later models on your RTX 4050. This can cause tiny numerical differences.

## 14. Questions you may be asked

**Is distillation bad, then?**
No. With T = 10, clean accuracy was higher in 4 of 5 seeds (+0.6 points on average, not significant). With T = 1, the student is also well calibrated. We just found no clear benefit for predicting mixing proportions.

**Why does T = 10 make the student overconfident?**
We saw that the overconfidence tends to grow with T: the fitted temperature is about 1.0 with T = 1 and 1.5 to 1.8 with T = 10. Our explanation is that, at high T, the student copies the differences between the teacher's raw scores more than its actual probabilities, while the hard-label part pushes it to be even surer. We did not test that explanation directly, so present it as a hypothesis.

**Why not report only the scaled results?**
The normal softmax was our main metric, decided before the experiments, and changing it afterwards would be cherry-picking. The scaled results explain *why* we see the main result.

**Did you use the test set to choose anything?**
Epochs, settings and fitted temperatures were all chosen on validation images. We did see test results between the steps, so steps 2 and 3 are follow-up questions inspired by earlier results.

**Why blend only images from different classes?**
With two images of the same class, the correct answer is simply 100% that class, so there would be no proportions to predict.

**Why start at λ = 0.5 and not 0?**
A blend with 30% A and 70% B is the same as one with 70% B and 30% A. Values from 0.5 up already cover every case.

## 15. Where everything is

### Order of the notebooks

Each training notebook has a matching test notebook. The work was done from top to bottom:

| Training | Test | Topic | Author |
|---|---|---|---|
| 01, 02, 03 | – | Data, baseline, teacher | Your partner |
| 04 | 05 and 05b | Distilled student: blur and blends | You |
| 04b | 05c | Five seeds | You |
| 04c | 05d | Tuned settings | You |
| 04d | 05e | MixUp training | You |
| – | 06 | Final analysis | You |

In total, the results use 44 trained models: 2 from your partner's notebooks and 42 from yours.

### Code

| File | What it contains |
|---|---|
| [src/utils.py](src/utils.py) | Data loading, settings, and the exact version of every trained model |
| [src/models.py](src/models.py) | The student, the teacher and the "knows nothing" teacher |
| [src/training.py](src/training.py) | The three training loops: normal, distillation and MixUp |
| [src/corruptions.py](src/corruptions.py) | Blur and blending |
| [src/evaluation.py](src/evaluation.py) | Metrics and statistics |

Each trained model is stored on Weights & Biases. [fetch_checkpoint](src/utils.py#L180) downloads it and checks that it is exactly the expected file, so nobody can use the wrong model by accident.

### Best figures for the presentation

| Figure | Use it to show |
|---|---|
| [report_main_question.png](results/report_main_question.png) | The answer to the research question |
| [report_confidence.png](results/report_confidence.png) | Why it happens |
| [report_comparisons.png](results/report_comparisons.png) | All comparisons at once |
| [mixup_examples.png](results/mixup_examples.png) | What a blend looks like and what each model says |
| [mixup_training_shares.png](results/mixup_training_shares.png) | That models choose one class instead of splitting |
| [report_accuracy_blur.png](results/report_accuracy_blur.png) | Clean and blurred accuracy |

The summary of all models and every comparison are also saved as tables: [report_overview.csv](results/report_overview.csv) and [report_comparisons.csv](results/report_comparisons.csv).
