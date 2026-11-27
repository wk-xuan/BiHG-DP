"""Read, discover, and save the reference process used to label a run."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pm4py
from pm4py.objects.bpmn.importer import importer as bpmn_importer
from pm4py.objects.conversion.bpmn import converter as bpmn_converter
from pm4py.objects.log.obj import Event, EventLog, Trace


@dataclass(frozen=True)
class ReferenceModelSummary:
    modelType: str
    placeCount: int
    transitionCount: int
    visibleTransitionCount: int
    silentTransitionCount: int
    arcCount: int
    sourcePath: Path


@dataclass(frozen=True)
class ReferenceModelArtifact:
    net: object
    initialMarking: object
    finalMarking: object
    summary: ReferenceModelSummary


def _reference(net, initial, final, path: Path) -> ReferenceModelArtifact:
    visible = sum(transition.label is not None for transition in net.transitions)
    if not net.places or not visible or not initial or not final:
        raise ValueError("Reference process needs visible activities and initial and final markings.")
    return ReferenceModelArtifact(net, initial, final, ReferenceModelSummary(
        modelType=path.suffix.removeprefix(".").upper(),
        placeCount=len(net.places),
        transitionCount=len(net.transitions),
        visibleTransitionCount=visible,
        silentTransitionCount=len(net.transitions) - visible,
        arcCount=len(net.arcs),
        sourcePath=path,
    ))


def loadReferenceModel(path: str | Path) -> ReferenceModelArtifact:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Reference process file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".bpmn":
        net, initial, final = bpmn_converter.apply(bpmn_importer.apply(str(path)))
    elif suffix == ".pnml":
        net, initial, final = pm4py.read_pnml(str(path))
    else:
        raise ValueError("Reference process must be a BPMN or PNML file.")
    return _reference(net, initial, final, path)


def prepareReferenceModel(trainingEvents, target: Path, source: Path | None, noise_threshold: float):
    if target.exists():
        raise FileExistsError(target)
    if source is None:
        if not 0 <= noise_threshold <= 1:
            raise ValueError("The reference noise threshold must be between 0 and 1.")
        log = EventLog([
            Trace([Event({"concept:name": event["activity"]}) for event in events],
                  attributes={"concept:name": caseId})
            for caseId, events in trainingEvents.items()
        ])
        net, initial, final = pm4py.discover_petri_net_inductive(
            log, noise_threshold=noise_threshold, multi_processing=False,
        )
    else:
        supplied = loadReferenceModel(source)
        net, initial, final = supplied.net, supplied.initialMarking, supplied.finalMarking

    _reference(net, initial, final, target)
    pm4py.write_pnml(net, initial, final, str(target))
    return loadReferenceModel(target)
