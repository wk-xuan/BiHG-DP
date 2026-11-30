# BiHG-DP

**Bidirectional Heterogeneous Graph Deviation Predictor**

BiHG-DP predicts whether an ongoing process case will deviate structurally from a reference process after its observed event prefix. This repository includes BiHG-DP, four comparison baselines, and five ablation variants.

[Quick start](#quick-start) · [Paper benchmark and reproduction](#paper-benchmark-and-reproduction) · [Three-seed results](paper/results/README.md)

## Installation

Use Python 3.13. Run these commands from the project root. The activation command below is for PowerShell. On Linux or macOS, use `source .venv/bin/activate` and install PyTorch for your platform.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For GPU runs, install a CUDA-enabled build of PyTorch 2.11.0 in place of the CPU build. The default `--device auto` uses CUDA when available. You can also pass `--device cpu` or `--device cuda`. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/)

## Event logs

Download one log and create its destination directory under the project root. The command reads the path in the table by default. You can pass `--data <path>` to use another location.

| `--dataset` | Download | Default path |
| --- | --- | --- |
| `helpdesk` | [Helpdesk CSV](https://doi.org/10.17632/39bp3vv62t.1) | `EventData/Helpdesk/helpdesk.csv` |
| `mobis` | [DFKI MobIS Challenge 2019](https://www.dfki.de/web/forschung/projekte-publikationen/publikation/10258) | `EventData/MobIS/mobis_challenge_log_2019_only_complete_cases.csv` |
| `bpic12a`, `bpic12o` | [BPI Challenge 2012](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f) | `EventData/BPIC12/BPI_Challenge_2012.xes.gz` |
| `bpic17a`, `bpic17o` | [BPI Challenge 2017](https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b) | `EventData/BPIC17/BPI Challenge 2017.xes.gz` |
| `bpic20dom` | [BPI Challenge 2020 logs](https://icpmconference.org/2020/bpi-challenge/) | `EventData/BPIC20/DomesticDeclarations.xes` |
| `bpic20int` | [BPI Challenge 2020 logs](https://icpmconference.org/2020/bpi-challenge/) | `EventData/BPIC20/InternationalDeclarations.xes` |
| `bpic20per` | [BPI Challenge 2020 logs](https://icpmconference.org/2020/bpi-challenge/) | `EventData/BPIC20/PermitLog.xes` |
| `bpic20pre` | [BPI Challenge 2020 logs](https://icpmconference.org/2020/bpi-challenge/) | `EventData/BPIC20/PrepaidTravelCost.xes` |
| `bpic20req` | [BPI Challenge 2020 logs](https://icpmconference.org/2020/bpi-challenge/) | `EventData/BPIC20/RequestForPayment.xes` |
| `sepsis` | [Sepsis Cases Event Log](https://doi.org/10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460) | `EventData/Sepsis/Sepsis Cases - Event Log.xes` |

Keep the official BPI 2012 and 2017 downloads compressed, or pass the decompressed XES path with `--data`. The A and O presets project the same input log onto completed `A_` and `O_` activities respectively. Use the full BPI 2017 application log so O events retain their application case IDs. You can also pass an existing A/O sublog with `--data`.

For MobIS, the default filename refers to the complete-case subset. To use the source CSV, pass its actual file path with `--data`. For BPIC 2020 and Sepsis, extract the XES from the archive or pass a downloaded `.xes.gz` with `--data`.

Helpdesk CSV uses `CaseID`, `ActivityID`, and `CompleteTimestamp`. XES uses the standard case and event `concept:name` keys and event `time:timestamp`. [Dataset field mappings](src/config.py)

## Quick start

For a quick run with Helpdesk, place only `helpdesk.csv` at the default path above.

```text
python run.py train --dataset helpdesk --device cpu --epochs 2 --output runs/helpdesk-quick
python run.py test --run-dir runs/helpdesk-quick --device cpu
```

These commands prepare a fresh run. Training splits the input by case into 70% training, 15% validation, and 15% test. The model and split seeds both default to 42 and can be set with `--seed` and `--data-seed`. By default, training discovers a reference Petri net from the training cases using the Inductive Miner and labels prefixes from alignment deviations. It fits feature encoders on training cases and uses validation to select the checkpoint and decision thresholds. Testing loads the completed run and applies those frozen thresholds to its held-out cases.

To use a process model you already have, add `--reference <path.bpmn>` or `--reference <path.pnml>` to the training command. For automatic discovery, `--noise-threshold` defaults to 0.2. The training prefixes need both classes. If discovery yields only one class, try a different noise threshold or supply a reference process. Reference models can produce different deviation labels, so compare scores only for runs using the same labeling protocol.

| Option | Choices |
| --- | --- |
| `--model` | `BiHG-DP` (default), `bpdpSeparate`, `bpdpCollective`, `prophet`, `pgtnet` |
| `--ablation` | `homogeneous`, `unidirectional`, `no_hard_negative`, `no_gru`, `no_attention` |

```text
python run.py train --dataset helpdesk --model pgtnet --output runs/helpdesk-pgtnet
python run.py test --run-dir runs/helpdesk-pgtnet
python run.py train --dataset helpdesk --ablation no_gru --output runs/helpdesk-no-gru
python run.py test --run-dir runs/helpdesk-no-gru
```

Omit `--epochs` for the model's default schedule. BiHG-DP and its ablations allow up to 300 epochs with early stopping. Each training run needs a new output directory. To evaluate a run again, pass `--output <new-file.json>` to `test`. If you move the source log, pass its new location using `test --data`.

| Local file | Contents |
| --- | --- |
| `reference.pnml`, `data_state.json` | Reference process, case split, and fitted data definitions |
| `checkpoint.pt`, `run.json` | Validation-selected checkpoint, run configuration, and frozen thresholds |
| `validation.json` | Validation metrics, selected epoch, and threshold selection details |
| `test.json` | Held-out AP, AUROC, Fixed 0.5 and Val-F1 results, and frozen FPR-budget results |

## Paper benchmark and reproduction

The paper uses 12 event logs, a frozen 70/15/15 case split (data seed 42), and model seeds 42, 123, and 2026. Eligible prefixes have at least two events. The paper labels use the fixed reference models and precomputed alignments identified in the [frozen artifact index](paper/ARTIFACTS.md) and [file-level checksums](paper/artifacts.csv). Supplying a reference model with `--reference` sets the model for a fresh run. Exact comparison with the paper also requires the matching event-log identity, case membership and order, and alignment artifacts. The index lists which inputs are bundled and where external inputs come from.

The revised BPIC20 Permit benchmark excludes `case:Overspent`, `case:OverspentAmount`, and `case:TotalDeclared` before feature preparation. The public preset applies these exclusions. For the structural comparison in Figure 6, `unidirectional`, `homogeneous`, and `no_attention` correspond to unidirectional graph, relation-shared encoding, and mean pooling. Each contrast uses the paper's main BiHG-DP run at seed 42 as the full-model reference. The separate three-seed NoHNR comparison uses `no_hard_negative`.

### Frozen validation FPR budgets

For each run and budget (1%, 5%, or 10%), the evaluator allows at most `floor(budget × number of validation negatives)` validation false positives. It treats equal scores as a group, maximizes recall, and breaks ties by fewer false positives and then a higher threshold. A finite threshold predicts positive at `score >= threshold`. The evaluator can reject all prefixes when the budget admits no positive detections.

The selected threshold is frozen before test scoring. The test output reports realized FPR, recall, precision, confusion counts, and whether the test FPR met the nominal budget. Val-F1 is held-out F1 at the threshold maximizing validation F1. AP and AUROC use the continuous held-out scores.

To evaluate saved validation and test predictions, use the offline command. Each JSON can supply `y_true` and `y_score` arrays of binary labels and positive-class probabilities. Use separate files from the same model run. If the files include prefix lengths, the evaluator uses prefixes of length two or greater. The validation population must contain both classes.

```text
python run.py evaluate-fpr --validation path/to/validation.json --test path/to/test.json --output runs/frozen-fpr.json
```

Runs created before budget support retain the existing `test.json` fields. If validation and test probabilities are available for those runs, the offline command can compute the frozen-budget results.

### Published results

The [paper tables](paper/results/README.md) include the five-method three-seed ranking and classification results, frozen-budget results, the paired three-seed NoHNR comparison, and the seed-42 data behind Figure 6. Seed-level metrics are aggregated with sample standard deviations. Macro means give each log equal weight.

## Source layout

```text
run.py                 Training, testing, and offline FPR evaluation
src/config.py          Dataset, model, and training presets
src/preprocessing/     Log loading, case splits, alignment labels, and features
src/graph/             Graph construction and tensor encoding
src/models/            BiHG-DP and ablations
src/baselines/         BPDP, PROPHET, and PGTNet
src/train/             Training and checkpoint selection
src/evaluate/          Metrics and threshold selection
paper/                 Paper tables and frozen artifact index
```

The PGTNet classification baseline uses upstream PGTNet configurations and GraphGPS encoders. [PGTNet license](src/baselines/pgtnet/PGTNET_LICENSE.txt) · [GraphGPS license](src/baselines/pgtnet/UPSTREAM_LICENSE.txt)
