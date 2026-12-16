# Experimental Protocol

## Data and models

EuroSAT RGB (27,000 images, ten classes, 64 × 64 pixels) is partitioned into stratified training, validation and test subsets (70/15/15; split seed 0). The fixed split is stored in `data/eurosat_split_seed0.npz`. The teacher is a partially fine-tuned ImageNet-pretrained ResNet-18; all students use the same compact BasicCNN. Training uses geometric augmentation, AdamW, exponential learning-rate decay and early stopping on validation accuracy.

## Experiments

1. Supervised baseline, teacher and knowledge distillation (T = 10, α = 0.5).
2. Original-checkpoint corruption evaluation: Gaussian blur, Gaussian noise and contrast reduction at five non-clean severity levels. Notebook `05a_Corruption_Robustness.ipynb` reproduces this experiment independently.
3. MixUp evaluation on fixed pairs of images from distinct classes, with mixing weights 0.5–1.0; soft targets represent synthetic pixel mixing proportions.
4. Five paired training seeds and validation-based hyperparameter selection for distillation and label smoothing.
5. MixUp-trained teacher, student distilled from that teacher on clean inputs, and directly MixUp-trained student.
6. Combined analysis with clean-validation temperature scaling.

## Metrics and inference

Clean and corrupted accuracy, mean corruption accuracy, negative log-likelihood, Brier score and expected calibration error characterize classification. Teacher agreement, KL divergence and error consistency characterize predictive similarity. MixUp evaluation includes Brier score, soft cross-entropy, pair mass and predicted mixing share. Original-checkpoint comparisons use paired image-level bootstrap and exact McNemar tests with Holm correction; replicated student comparisons use paired seed-level differences and t-intervals.

## Reproducibility and limitations

Model artifacts are pinned by version and digest. The complete corruption reproduction stores outputs separately from historical results. The combined analysis requires the prediction archives and metric tables produced by notebooks 05c–05e. The split is not geographically independent; original corruption results for noise and contrast reflect one trained instance per model. The two teachers were each trained once, five student seeds provide limited statistical power, and the original seed-0 baseline used different hardware. MixUp targets are synthetic pixel proportions, not measured land-cover fractions. Follow-up experiments motivated by test findings are exploratory.

See `README.md` for setup and notebook entry points.
