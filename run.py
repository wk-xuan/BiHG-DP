"""BiHG-DP: Bidirectional Heterogeneous Graph Deviation Predictor."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from src.config import (
    ABLATIONS,
    DATASET_CONFIGS,
    DEFAULT_OUTPUT_ROOT,
    MAIN_MODEL_NAME,
    MODEL_NAMES,
    DatasetConfig,
    ExperimentConfig,
    LabelConfig,
    ModelConfig,
    OutputConfig,
    SplitConfig,
    TrainingConfig,
    createExperimentConfig,
)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def seed(value):
    number = int(value)
    if not 0 <= number < 2**32:
        raise argparse.ArgumentTypeError("expected an integer between 0 and 4294967295")
    return number


def resolve_device(requested):
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build.")
    return requested


def training_options(training, args):
    updates = {"modelSeed": args.seed, "preferredDevice": resolve_device(args.device)}
    if args.batch_size is not None:
        updates["batchSize"] = args.batch_size
    if args.epochs is not None:
        updates.update(maximumEpochs=args.epochs, earlyStopWarmupEpochs=min(
            training.earlyStopWarmupEpochs, args.epochs,
        ))
        if args.epochs < training.hardNegativeWarmupEpochs + training.hardNegativeRampEpochs:
            ramp = min(args.epochs, training.hardNegativeRampEpochs)
            updates.update(hardNegativeWarmupEpochs=args.epochs - ramp, hardNegativeRampEpochs=ramp)
    return replace(training, **updates)


def write_json(path, value):
    from src.train.output_writer import makeJsonSafe

    with path.open("x", encoding="utf-8") as stream:
        json.dump(makeJsonSafe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load_run(run_dir, data_path, device):
    run_path = run_dir / "run.json"
    checkpoint_path = run_dir / "checkpoint.pt"
    if not run_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"{run_dir} has no completed training run. Run 'train' first.")
    with run_path.open(encoding="utf-8") as stream:
        run = json.load(stream)
    saved = run["config"]
    dataset = DatasetConfig(**(saved["dataset"] | {
        "relativePath": data_path.resolve() if data_path else Path(saved["dataset"]["relativePath"]),
        "relationalEntityColumns": tuple(saved["dataset"]["relationalEntityColumns"]),
    }))
    label = LabelConfig(**(saved["label"] | {
        key: tuple(saved["label"][key]) for key in ("ignoredLogActivities", "ignoredModelActivities")
    }))
    config = ExperimentConfig(
        dataset=dataset,
        model=ModelConfig(**saved["model"]),
        split=SplitConfig(**saved["split"]),
        label=label,
        training=TrainingConfig(**(saved["training"] | {"preferredDevice": resolve_device(device)})),
        output=OutputConfig(runMode="test", outputRoot=run_dir),
    )
    return config, run, checkpoint_path


def train(args):
    import torch

    from src.preprocessing.preprocessor import prepare_training

    model_name = args.ablation or args.model
    output = args.output or DEFAULT_OUTPUT_ROOT / args.dataset / f"{model_name}-seed{args.seed}"
    run_dir = output.resolve()
    config = createExperimentConfig(
        args.dataset, args.model, ablation=args.ablation,
        dataPath=args.data.resolve() if args.data else None, outputRoot=run_dir,
        splitConfig=SplitConfig(dataSeed=args.data_seed),
    )
    config = replace(config, training=training_options(config.training, args))
    if not config.dataset.logPath.is_file():
        raise FileNotFoundError(f"Event log not found: {config.dataset.logPath}")
    if args.reference is not None and not args.reference.is_file():
        raise FileNotFoundError(f"Reference process not found: {args.reference}")
    if not 0 <= args.noise_threshold <= 1:
        raise ValueError("--noise-threshold must be between 0 and 1.")
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Preparing train and validation cases from {config.dataset.logPath}", flush=True)
    prepared = prepare_training(
        config, run_dir, reference_path=args.reference, noise_threshold=args.noise_threshold,
    )
    print(f"Training {config.model.name} on {config.training.preferredDevice}", flush=True)
    if config.model.backend == "native":
        from src.train.runtime import train_native

        result, checkpoint = train_native(config, prepared)
    else:
        from src.baselines.runtime import train_baseline

        result, checkpoint = train_baseline(config, prepared)
    with (run_dir / "checkpoint.pt").open("xb") as stream:
        torch.save(checkpoint, stream)
    write_json(run_dir / "validation.json", result)
    # The completed run becomes available to the test command after selection and saving.
    write_json(run_dir / "run.json", {
        "config": asdict(config),
        "decisionThreshold": result["decisionThreshold"],
        "validationF1Threshold": result.get("validationF1Threshold"),
        "validationFprBudgets": result["validationFprBudgets"],
    })
    print(f"Validation results: {run_dir / 'validation.json'}")
    print(f"Next: python run.py test --run-dir \"{run_dir}\"")


def test(args):
    import torch

    from src.evaluate.frozen_fpr import apply_frozen_fpr_budgets
    from src.evaluate.threshold_strategies import point_metrics, ranking_metrics
    from src.preprocessing.preprocessor import prepare_testing

    run_dir = args.run_dir.resolve()
    output = args.output.resolve() if args.output else run_dir / "test.json"
    if output.exists():
        raise FileExistsError(f"Test output already exists: {output}. Choose a new --output path.")
    config, run, checkpoint_path = load_run(run_dir, args.data, args.device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    print(f"Preparing held-out cases for {config.model.name}", flush=True)
    prepared = prepare_testing(config, run_dir)
    if config.model.backend == "native":
        from src.train.runtime import score_native

        _, targets, scores = score_native(config, prepared, checkpoint)
    else:
        from src.baselines.runtime import score_baseline

        _, targets, scores = score_baseline(config, prepared, checkpoint)
    targets = [int(target) for target in targets]
    if targets != [sample["relativeTarget"] for sample in prepared.testSamples]:
        raise RuntimeError("Test predictions are not in the same order as their targets.")
    labels = [int(target > 0) for target in targets]
    scores = [float(score) for score in scores]
    ranking = ranking_metrics(labels, scores)
    best_f1 = run["validationF1Threshold"]
    result = {
        "dataset": config.dataset.name,
        "model": config.model.name,
        "testCases": len(prepared.caseSplit.testIds),
        "testPrefixes": len(labels),
        "fixed_0_5": point_metrics(labels, scores, float(run["decisionThreshold"])),
        "validation_max_f1": point_metrics(labels, scores, float(best_f1)) if best_f1 is not None else None,
        "average_precision": ranking["average_precision"],
        "auroc": ranking["auroc"],
    }
    if "validationFprBudgets" in run:
        result["frozen_validation_fpr_budgets"] = apply_frozen_fpr_budgets(
            labels, scores, run["validationFprBudgets"],
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print(f"Test results: {output}")


def evaluate_fpr(args):
    from src.evaluate.frozen_fpr import (apply_frozen_fpr_budgets, freeze_validation_fpr_budgets,
                                         read_prediction_json)

    if args.output.exists():
        raise FileExistsError(f"Evaluation output already exists: {args.output}. Choose a new --output path.")
    if args.validation.samefile(args.test):
        raise ValueError("validation and held-out test predictions must be different files")
    validation_labels, validation_scores = read_prediction_json(args.validation, "validation")
    selections = freeze_validation_fpr_budgets(validation_labels, validation_scores)
    if selections is None:
        raise ValueError("validation predictions need both positive and negative labels for FPR selection")
    test_labels, test_scores = read_prediction_json(args.test, "test")
    result = apply_frozen_fpr_budgets(test_labels, test_scores, selections)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"frozen_validation_fpr_budgets": result})
    print(f"Frozen FPR test results: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="prepare train/validation data and select a model")
    train_parser.add_argument("--dataset", required=True, choices=DATASET_CONFIGS)
    train_parser.add_argument("--model", choices=MODEL_NAMES, default=MAIN_MODEL_NAME)
    train_parser.add_argument("--ablation", choices=ABLATIONS, help="change one component of the main model")
    train_parser.add_argument("--data", type=Path, help="event log; defaults to the dataset path under EventData/")
    train_parser.add_argument("--reference", type=Path, help="optional reference BPMN or PNML")
    train_parser.add_argument("--noise-threshold", type=float, default=0.2, help="Inductive Miner noise threshold")
    train_parser.add_argument("--seed", type=seed, default=42, help="model seed")
    train_parser.add_argument("--data-seed", type=seed, default=42, help="case split seed")
    train_parser.add_argument("--epochs", type=positive_int, help="override the model's default epoch limit")
    train_parser.add_argument("--batch-size", type=positive_int, help="override the model's default batch size")
    train_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train_parser.add_argument("--output", type=Path, help="new run directory")
    train_parser.set_defaults(handler=train)

    test_parser = commands.add_parser("test", help="evaluate held-out cases with a saved model and thresholds")
    test_parser.add_argument("--run-dir", type=Path, required=True)
    test_parser.add_argument("--data", type=Path, help="same event log at a different path")
    test_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    test_parser.add_argument("--output", type=Path, help="new JSON output; defaults to test.json in the run directory")
    test_parser.set_defaults(handler=test)

    fpr_parser = commands.add_parser("evaluate-fpr", help="apply validation FPR budgets to archived test predictions")
    fpr_parser.add_argument("--validation", type=Path, required=True, help="validation prediction JSON")
    fpr_parser.add_argument("--test", type=Path, required=True, help="held-out test prediction JSON")
    fpr_parser.add_argument("--output", type=Path, required=True, help="new evaluation JSON")
    fpr_parser.set_defaults(handler=evaluate_fpr)

    args = parser.parse_args()
    try:
        args.handler(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
