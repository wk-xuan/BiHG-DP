# BiHG-DP

**Bidirectional Heterogeneous Graph Deviation Predictor**

BiHG-DP predicts whether an ongoing process case will deviate structurally from a reference process after its observed event prefix. This repository includes BiHG-DP, four comparison baselines, and five ablation variants.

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

## Train, validate, and test

For a quick run with Helpdesk, place only `helpdesk.csv` at the default path above.

```text
python run.py train --dataset helpdesk --device cpu --epochs 2 --output runs/helpdesk-quick
python run.py test --run-dir runs/helpdesk-quick --device cpu
```

Training splits the input by case into 70% training, 15% validation, and 15% test. The model and split seeds both default to 42 and can be set with `--seed` and `--data-seed`. Training discovers a reference Petri net from the training cases using the Inductive Miner and labels prefixes from alignment deviations. It fits feature encoders on training cases and uses validation to select the checkpoint and maximum-F1 threshold. Testing loads the completed training run and evaluates the held-out cases with both the fixed 0.5 threshold and the validation-selected threshold.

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
| `checkpoint.pt`, `run.json` | Validation-selected checkpoint and run configuration |
| `validation.json` | Validation metrics, selected epoch, and decision threshold |
| `test.json` | Held-out AP, AUROC, and classification metrics at the two thresholds |

## Source layout

```text
run.py                 Training and test commands
src/config.py          Dataset, model, and training presets
src/preprocessing/     Log loading, case splits, alignment labels, and features
src/graph/             Graph construction and tensor encoding
src/models/            BiHG-DP and ablations
src/baselines/         BPDP, PROPHET, and PGTNet
src/train/             Training and checkpoint selection
src/evaluate/          Metrics and thresholds
```

The PGTNet classification baseline uses upstream PGTNet configurations and GraphGPS encoders. [PGTNet license](src/baselines/pgtnet/PGTNET_LICENSE.txt) · [GraphGPS license](src/baselines/pgtnet/UPSTREAM_LICENSE.txt)
