"""Compute structural-deviation labels from Petri-net alignments."""
from __future__ import annotations

from itertools import islice

from pm4py.algo.conformance.alignments.petri_net.variants import (
    generator_dijkstra_no_heuristics as dijkstra,
)
from pm4py.objects.log.obj import Event, Trace

from .labeler import SKIP_MARK, createDeviationType, extractDeviations


def _move_key(moves):
    def part(value):
        if value is None:
            return (0, "")
        if value == SKIP_MARK:
            return (1, "")
        return (2, str(value))
    return tuple((part(log), part(model)) for log, model in moves)


def _align(sequence, reference):
    trace = Trace([Event({"concept:name": activity}) for activity in sequence])
    parameters = {
        dijkstra.Parameters.PARAM_TRACE_COST_FUNCTION: [10_000] * len(trace),
        dijkstra.Parameters.PARAM_MODEL_COST_FUNCTION: {
            transition: 1 if transition.label is None else 10_000
            for transition in reference.net.transitions
        },
        dijkstra.Parameters.PARAM_SYNC_COST_FUNCTION: {
            transition: 0 for transition in reference.net.transitions
        },
        dijkstra.Parameters.PARAM_MAX_ALIGN_TIME_TRACE: 30.0,
    }
    candidates = islice(dijkstra.apply(
        trace, reference.net, reference.initialMarking, reference.finalMarking,
        parameters=parameters,
    ), 256)
    chosen = min(candidates, key=lambda result: _move_key(result["alignment"]), default=None)
    if chosen is None:
        raise RuntimeError("Alignment timed out or the reference model cannot reach its final marking.")
    return chosen


def labelCases(eventsByCase, reference, policy):
    variants = {}
    deviations = {}
    positions = {}
    for caseId, events in eventsByCase.items():
        sequence = tuple(event["activity"] for event in events)
        if sequence not in variants:
            changes = extractDeviations(_align(sequence, reference), policy)
            variants[sequence] = [{**change, "type": createDeviationType(change)} for change in changes]
        deviations[caseId] = variants[sequence]
        positions[caseId] = sorted({change["position"] for change in deviations[caseId]})
    return positions, deviations
