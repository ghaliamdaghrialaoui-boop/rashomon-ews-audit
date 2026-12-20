# Results

Outputs written by the scripts (folder `RESULTS_DIR`). Trained models (`*.keras`, `*.joblib`) are distributed
as a release archive rather than in the repository.

| Folder | Content | Script |
|---|---|---|
| `profiling/`, `rep_seed43/split/` | Student-level split indices (`split_students_B.csv`, `split_students_J.csv`) | 01, 03 |
| `fixed_split/`, `rep_seed43/fixed_split/` | Per-model test predictions, validation AUC, training summaries | 02, 03 |
| `rashomon_validation/` | Validation and test AUC of every model | 06 |
| `v2/split42/`, `v2/split43/` | Rashomon sets, per-student ambiguity and predictions | 10 |
| `v2/seed_baseline/`, `v2/seed_models/` | Seed-baseline predictions and seed copies | 13, 04 |
| `v2/extended_rashomon/`, `v2/reviewer_checks/`, `v2/reviewer2/` | Extended set, sensitivity analyses, fairness and profiles | 08, 12, 14 |
| `v3/data_description/` | Exact counts and retained record identifiers | 05 |
| `v3/auc_equivalence/`, `v3/val_predictions/` | Paired AUC differences; per-model validation predictions | 07 |
| `v3/nested_sets/` | Membership and tolerances of every set variant | 09 |
| `v3/inference/` | Family-level comparisons and fairness with group sizes | 15 |
| `v3/selective/` | Selective prediction per configuration and family level | 16 |
| `v3/plans/` | Donor pools, plan indices and costs, calibration, durability, examples | 17 |
| `v3/reconciliation/` | Reconciliation versus averaging | 18 |
| `v3/temporal/`, `v3/module_holdout/` | Temporal and module hold-out predictions and audits | 19, 20 |
