# Rashomon-Aware Decision Audit for Student Early-Warning Systems

Code for the article *"A Rashomon-Aware Decision Audit Framework for Student Early-Warning Systems"*
(G. Mdaghri-Alaoui, I. Khabbachi, A. Zouhair, E. En-Naimi), International Journal of Intelligent Engineering and Systems.

The audit asks whether near-optimal early-warning models make the same decisions about the same students.
It measures decision ambiguity across the Rashomon set, the validity of robust plans built from observed donor
trajectories, the value of model disagreement for selective prediction, and the robustness–need trade-off,
with a temporal (2013 → 2014) and a leave-one-module-out hold-out.

![Audit framework](figures/fig1_audit_framework.png)

## Data

The Open University Learning Analytics Dataset (OULAD) is public (CC BY 4.0):
https://analyse.kmi.open.ac.uk/open_dataset. Download it and place the CSV files in `data/oulad/`.
The data are not redistributed here; every derived file can be rebuilt from the public dataset with these scripts.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10 or later. The deep models use TensorFlow/Keras; a GPU is optional.

## Configuration

All paths are set in `config.py` and can be overridden with environment variables:

| Variable | Default | Content |
|---|---|---|
| `OULAD_PATH` | `data/oulad` | OULAD CSV files |
| `RESULTS_DIR` | `results` | All outputs (splits, models, predictions, tables) |
| `PIPELINE_FILE` | `src/1_data_and_models/02_pipeline_training.py` | Feature and training pipeline |

## Order of execution

Run the scripts in this order; each step reads the outputs of the previous ones.

| Step | Script | Article |
|---|---|---|
| **1. Data and models** | | |
| 01 | `src/1_data_and_models/01_features_and_split1.py` | Section 3.1 (split 1, seed 42) |
| 02 | `src/1_data_and_models/02_pipeline_training.py` (with `OULAD_FIXED_SPLIT=results/profiling`) | Table 2, Table 3 |
| 03 | `src/1_data_and_models/03_split2_training.py` | Section 3.1 (split 2, seed 43) |
| 04 | `src/1_data_and_models/04_seed_copies_training.py` | Section 3.2 (extended sets) |
| 05 | `src/1_data_and_models/05_data_description.py` | Section 3.1 (exact counts, retained records) |
| **2. Rashomon sets** | | |
| 06 | `src/2_rashomon_sets/06_rashomon_sets.py` | Table 3, Section 4.2 |
| 07 | `src/2_rashomon_sets/07_auc_equivalence.py` | Section 3.2 (paired AUC differences, non-inferiority) |
| 08 | `src/2_rashomon_sets/08_extended_rashomon_set.py` | Section 4.2 |
| 09 | `src/2_rashomon_sets/09_nested_sets.py` | Sections 3.2 and 4.2 (membership, fixed-cutoff set) |
| **3. Decision ambiguity** | | |
| 10 | `src/3_decision_ambiguity/10_ambiguity_and_stability.py` | Table 4, Sections 4.1–4.2 |
| 11 | `src/3_decision_ambiguity/11_fixed_size_and_recalibration.py` | Section 4.2 |
| 12 | `src/3_decision_ambiguity/12_epsilon_sensitivity.py` | Section 4.2 |
| 13 | `src/3_decision_ambiguity/13_seed_baseline.py` | Section 4.2 (seeds versus model families) |
| 14 | `src/3_decision_ambiguity/14_brier_fairness_profiles.py` | Section 4.2 (who is affected, Brier-based set) |
| 15 | `src/3_decision_ambiguity/15_family_level_inference.py` | Section 4.2 (family-level inference, fairness) |
| **4. Selective prediction** | | |
| 16 | `src/4_selective_prediction/16_selective_prediction.py` | Table 6, Section 4.4 |
| **5. Robust plans** | | |
| 17 | `src/5_robust_plans/17_robust_plans.py` | Table 5, Table 7, Sections 4.3 and 4.5 |
| **6. Comparisons and hold-outs** | | |
| 18 | `src/6_comparisons_and_holdouts/18_reconciliation.py` | Section 4.5 (reconciliation versus averaging) |
| 19 | `src/6_comparisons_and_holdouts/19_temporal_holdout.py` | Section 4.6 (2013 → 2014) |
| 20 | `src/6_comparisons_and_holdouts/20_module_holdout.py` | Section 4.6 (leave-one-module-out) |

Steps 01–04, 13, 19 and 20 train models. All other steps reuse the saved models and predictions.
Steps 19 and 20 save each model as soon as it is trained and resume automatically if interrupted.

## Reproducibility details

- **Splits:** student-level, stratified by outcome, grouped so that all enrolments of a student fall in the same set
  (70/15/15), seeds 42 and 43, fixed across horizons.
- **Models:** LogReg, XGBoost, CNN2D–LSTM, GRU-Only, BiGRU-Attention, Transformer; hyperparameters in
  `02_pipeline_training.py`; training seed 42; seed copies 43–46.
- **Rashomon set:** validation AUC within ε = 0.01 of the best model.
- **Decisions:** threshold τ = 0.5; selection budgets 10, 20 and 30%.
- **Plans:** donors of the same module and presentation, every enrolment of the target student excluded,
  K = 20/40/60 nearest donors; three donor pools (validation + test, training, previous presentation).
- **Inference:** 95% percentile intervals from 1,000 bootstrap resamples of students (all enrolments of a student
  drawn together), paired when methods are compared on the same students, conditional on the fitted models;
  family-level effects are means over configurations; minimum detectable effect = 2.8 standard errors.

## Outputs

`results/` contains the split indices, per-model validation and test predictions, Rashomon-set membership,
donor and plan indices, and every table of the article (see `results/README.md`).

## Citation

If you use this code, please cite the article above.
