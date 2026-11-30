# Paper result tables

These CSVs report held-out prefix-level results on 12 event logs. The case split uses data seed 42, and the three model seeds are 42, 123, and 2026. The minimum prefix length is 2. The BPIC20 Permit rows use the revised experiment with retrospective attributes excluded.

| File | Rows | Contents |
| --- | ---: | --- |
| [`main_ranking_3seed.csv`](main_ranking_3seed.csv) | 65 | Val-F1, average precision (AP), and ROC-AUC for five methods, with 60 log–method rows and five equal-weight macro averages. Log rows include all three seed values and the within-log leaders. |
| [`main_classification_per_seed.csv`](main_classification_per_seed.csv) | 360 | Confusion counts and metrics at fixed 0.5 and the validation-max-F1 threshold, for each log, method, and seed. |
| [`main_classification_3seed.csv`](main_classification_3seed.csv) | 120 | Three-seed means and sample standard deviations for the same classification working points. |
| [`main_fpr_per_seed.csv`](main_fpr_per_seed.csv) | 540 | Validation-selected 1%, 5%, and 10% FPR decisions and their held-out results. |
| [`main_fpr_3seed.csv`](main_fpr_3seed.csv) | 180 | Means, sample standard deviations, and test-budget attainment counts by log, method, and FPR cap. |
| [`no_hnr_per_log_3seed.csv`](no_hnr_per_log_3seed.csv) | 12 | Per-log three-seed metrics for the full main model and the no-hard-negative-reweighting ablation (NoHNR). |
| [`no_hnr_paired_deltas.csv`](no_hnr_paired_deltas.csv) | 12 | Paired full-minus-NoHNR differences by seed and their mean and sample standard deviation. |
| [`no_hnr_summary.csv`](no_hnr_summary.csv) | 28 | Two model summaries and metric-level win/loss/tie counts across all logs. |
| [`figure6_seed42.csv`](figure6_seed42.csv) | 81 | 72 F1 cells across panels (a) and (b) plus nine metric values across the three panel-(c) examples. |

Classification and ranking metrics are proportions. Fields ending in `_pp` are percentage-point differences. In the NoHNR tables, `q99_neg` is the 99th percentile of negative scores, expressed on a 0–100 scale. Macro rows weight logs equally. The ranking table computes a mean within each seed before computing the sample standard deviation across seeds.

The FPR tables express each cap as an integer percentage. The allowed false-positive count is the floor of the cap times the number of negative prefixes. The validation threshold is carried into test unchanged. `decision_rule=rejectAll` is recorded with an empty threshold. `test_budget_met` compares the held-out false-positive count with the held-out negative count's integer budget. `test_seeds_met` is the number of seeds meeting that budget. `validation_population_sha256` identifies the frozen validation population. The other unprefixed point metrics and confusion counts are held-out values.

`full_main` uses the main BiHG-DP runs. `no_hnr` uses the paired ablation runs. `strict_oracle_rec_*` describes the best achievable test recall subject to the test false-positive budget and is a retrospective ranking diagnostic. The migration term is the frozen recall difference minus the corresponding strict oracle difference. Effective wins and losses in `no_hnr_summary.csv` apply a 0.2 percentage-point tie band.
