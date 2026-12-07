# EuroSAT Knowledge Distillation and Robustness

Advanced Machine Learning — Group Project

This project investigates the effect of knowledge distillation on the accuracy and corruption robustness of a compact CNN. A baseline student, a ResNet-18 teacher and a distilled student are evaluated on EuroSAT RGB under clean, noisy, blurred and reduced-contrast conditions.

## Setup

Reference environment: Python 3.11.14, PyTorch 2.5.1, Torchvision 0.20.1, CUDA 12.1.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m notebook
```

## Experimental protocol

- EuroSAT RGB: 27,000 images, 10 classes, 64 × 64 pixels.
- Stratified train/validation/test split: 70/15/15, seed 0.
- All models use `data/eurosat_split_seed0.npz`.
- Test data are reserved for final evaluation.
- Experiment tracking: [Weights & Biases](https://wandb.ai/aml-uab-2026/eurosat-knowledge-distillation).

## Structure

- `notebooks/`: data preparation, training, distillation and evaluation.
- `src/`: reusable model, training and evaluation utilities.
- `data/`: dataset and split manifest.
- `checkpoints/`, `results/`, `wandb/`: generated outputs.

## References

- [EuroSAT](https://github.com/phelber/EuroSAT)
- [PyTorch](https://pytorch.org/)
- [Weights & Biases](https://docs.wandb.ai/)
