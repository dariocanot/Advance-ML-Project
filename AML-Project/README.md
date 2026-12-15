# EuroSAT Knowledge Distillation and MixUp

Advanced Machine Learning — Group Project

When two satellite images from different classes are blended, does a student trained with knowledge distillation predict the mixing proportions more accurately than an identical student trained only on hard labels?

A compact CNN is trained on EuroSAT RGB with hard labels (baseline) or with hard labels and the soft predictions of a ResNet-18 teacher (distilled). Both are evaluated on MixUp blends of test images. Blending is used only at evaluation, except in a separate extension that trains a teacher and a student with MixUp. Robustness to Gaussian blur is a secondary experiment.

## Main results

Test set, mean over five training seeds (teachers: one model). The MixUp error is the Brier score against the mixing proportions for 50/50 blends; lower is better. The scaled column applies one temperature per model, fitted on clean validation images.

| Model | Clean accuracy | MixUp error | MixUp error, scaled |
|---|---|---|---|
| Baseline student (hard labels) | 94.2% | 0.578 | 0.568 |
| Distilled student (T = 10, α = 0.5) | 94.8% | 0.653 | 0.572 |
| Distilled student, tuned (T = 1, α = 0.9) | 94.4% | 0.544 | 0.553 |
| Label-smoothing student, tuned (ε = 0.3) | 94.2% | 0.368 | 0.624 |
| Student distilled from the MixUp teacher | 94.3% | 0.430 | 0.550 |
| Student trained with MixUp | 93.6% | 0.314 | 0.425 |
| Teacher (ResNet-18) | 96.9% | 0.544 | 0.512 |
| MixUp teacher (ResNet-18) | 97.0% | 0.312 | 0.424 |

- Distillation with the settings fixed in advance does not improve the prediction of mixing proportions. Its error is higher than the baseline's in all five seeds (+0.076, 95% interval [0.020, 0.131]; p = 0.079 after Holm correction).
- The gap is explained by overconfidence: after temperature scaling it is +0.004 [−0.048, 0.056].
- Distillation from a MixUp-trained teacher lowers the unscaled error, but not the scaled error. Only the student trained on blends clearly outperforms the baseline in both.
- A uniform prediction over the ten classes scores 0.40 on 50/50 blends, so the unscaled error rewards low confidence and should be read together with the scaled error.

The full analysis and its limitations are in `notebooks/06_Results_Analysis.ipynb`.

## Setup

Reference environment: Python 3.11, PyTorch 2.5.1, Torchvision 0.20.1, CUDA 12.1. Notebooks `01`–`05e` require a CUDA GPU.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m notebook
```

## Notebooks

Notebooks are listed in execution order. `01` downloads the dataset. The evaluation notebooks retrieve trained models from pinned Weights & Biases artifacts, which requires access to the project.

| Notebook | Content |
|---|---|
| `01_Dataset` | Dataset download and fixed stratified split |
| `02_Baseline_Student` | Student trained on hard labels |
| `03_Teacher` | ResNet-18 fine-tuned from ImageNet weights |
| `04_Knowledge_Distillation` | Student distilled from the teacher |
| `05_Robustness_Evaluation` | Clean test results and Gaussian blur |
| `05b_MixUp_Evaluation` | Main experiment on MixUp blends |
| `04b_Seed_Replicates`, `05c_Seed_Evaluation` | Both students with five training seeds |
| `04c_Hyperparameter_Sweep`, `05d_Tuned_Evaluation` | Tuned distillation against tuned label smoothing |
| `04d_MixUp_Training`, `05e_MixUp_Training_Evaluation` | Extension: MixUp-trained teacher and student |
| `06_Results_Analysis` | Combined results and interpretation |

`06` reads the predictions saved in `results/` by `05b`–`05e` and runs no model.

## Experimental protocol

- EuroSAT RGB: 27,000 images, 10 classes, 64 × 64 pixels.
- Stratified train/validation/test split: 70/15/15, seed 0, stored in `data/eurosat_split_seed0.npz`.
- Model selection, hyperparameter selection and temperature fitting use validation data only. Test data are reserved for the `05` notebooks.
- At each training seed, all students share the same initial weights and batch order.
- Experiment tracking: [Weights & Biases](https://wandb.ai/aml-uab-2026/eurosat-knowledge-distillation).

## Structure

- `notebooks/`: data preparation, training, evaluation and analysis.
- `src/`: models, training loops, image corruptions, metrics and statistics.
- `data/`: dataset and split manifest.
- `checkpoints/`, `results/`, `wandb/`: generated outputs, not versioned.

## References

- [EuroSAT](https://github.com/phelber/EuroSAT)
- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (Hinton et al., 2015)
- [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412) (Zhang et al., 2018)
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) (Guo et al., 2017)
- [PyTorch](https://pytorch.org/)
- [Weights & Biases](https://docs.wandb.ai/)
