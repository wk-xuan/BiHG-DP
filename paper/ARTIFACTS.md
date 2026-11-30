# Frozen paper artifacts

The public repository provides the code, the archived paper result tables, and the [file-level artifact index](artifacts.csv). Use the [result tables](results/README.md) to inspect the reported metrics without training. An exact replay from frozen inputs requires access to the separate experiment archive and the matching replay environment.

## Input identity

The paper uses the same frozen case population for each method. The split is 70% training, 15% validation, and 15% held-out test with data seed 42. The five-method comparison and the hard-negative ablation use model seeds 42, 123, and 2026. Eligible prefixes contain at least two events. The revised BPIC20 Permit inputs exclude `case:Overspent`, `case:OverspentAmount`, and `case:TotalDeclared` from the features.

For each of the 12 logs, the index identifies the event-log file, original reference process model, converted PNML, precomputed alignment, alignment manifest, case order, and frozen case split. It includes checksums and byte sizes as archived. The alignment manifests record the reference and log digests and the alignment policy. The index also identifies plans for checkpoint and threshold selection and for replaying the historical held-out evaluations.

The [upstream log links](../README.md#event-logs) are starting points for obtaining event data under the providers' terms. The registered BPIC12 A/O files are CSV projections, the BPIC17 A/O files are XES projections, and the MobIS file is the complete-case subset. Match the `event_log` checksum after obtaining the exact archive variant. Reference artifacts use BPDP-distributed process models for seven logs and data-derived normative models for five. The discovery implementation is available separately. [Trace-net miner](https://github.com/wk-xuan/trace-net-miner)

## Using the index

Each `archive_path` is relative to the root of the experiment archive. Preserve the original bytes and verify `bytes` and `sha256` before use. The CSV is metadata only. Replay inputs such as case splits, alignments, trained checkpoints, and per-prefix predictions are accessed through the separate archive. Use the upstream providers for the permitted log downloads. The public quick run constructs its own split and alignment labels, using a newly discovered reference model by default. Supplying `--reference` fixes that reference model. Exact paper replay also requires the archived split and alignments.

| Index role | Archive selection |
| --- | --- |
| `main_checkpoint_selection` and `paired_seed_plan` | Provenance for the selected validation checkpoints and paired model seeds. |
| `main_frozen_test_plan` | Use the November 20 plan for the 11 non-Permit logs and the November 24 revised plan for Permit. These give 165 and 15 paper test runs, respectively. |
| `validation_fpr_budget_points` and `validation_fpr_budget_freeze` | Use the archived validation-budget table for the 11 non-Permit logs and the revised Permit freeze record for Permit. The 1%, 5%, and 10% decisions were selected on validation and then applied to the held-out scores. |
| `seed42_full_main_and_variant_lineage` | The current seed-42 source index identifies the main-model checkpoints and the archived ablation checkpoints and test scores. Figure 6 compares the main model with the unidirectional, relation-shared, and mean-pooling variants. Use the revised Permit plans for its comparisons. |
| `no_hnr_training_plan` | The 24 runs for NoHNR seeds 123 and 2026 use the same frozen splits and corresponding full-model configurations, with hard-negative reweighting disabled. Seed 42 uses the previously archived NoHNR ablation, with revised Permit. The three-seed tables pair each of the three seeds with its matching main-model run. |
