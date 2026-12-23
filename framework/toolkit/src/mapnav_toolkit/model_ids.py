"""The model ids a model client reports, and the one rule that reads them against the requested id.

A command-line client may name several models for one call: the Claude CLI reports every model a call used (its
result event's ``modelUsage`` keys, joined by commas: ``"claude-haiku-5,claude-opus-5-5"`` when the CLI ran a small
helper model beside the requested one). The requested model ran when exactly one reported id is the requested id or
extends it (``<requested>-<suffix>``, a dated snapshot of an alias): ``requested_model_ran``. The agent core's usage
ledger (``mapnav_agent.gateways.ledger``) and the parse step (``mapnav_agent.map_parsing``, the toolkit's
``map_parse.seed`` and ``map_parse.entry_errors``) all read reported ids by these functions, so a call one of them
accepts the others accept too."""
from __future__ import annotations


def reported_model_ids(value) -> list[str]:
    """The model ids of a call's ``model_reported``: a comma-joined string (the Claude CLI's), or a list of ids (a
    parse entry's provenance); [] when none was reported."""
    if isinstance(value, (list, tuple)):
        return [part.strip() for part in value if isinstance(part, str) and part.strip()]
    if not isinstance(value, str):
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def requested_model_matches(requested, reported) -> list[str]:
    """The reported ids that are ``requested`` or extend it (``<requested>-<suffix>``)."""
    if not isinstance(requested, str) or not requested:
        return []
    return [i for i in reported_model_ids(reported) if i == requested or i.startswith(requested + "-")]


def requested_model_ran(requested, reported) -> str | None:
    """The reported id that shows the requested model ran (the only match, ``requested_model_matches``), else None:
    no id reported, none matching (another model answered), or several matching (the reported ids do not single one
    out). Other reported ids beside the match (a client's helper model) do not change the answer."""
    matches = requested_model_matches(requested, reported)
    return matches[0] if len(matches) == 1 else None


def model_snapshot(requested, reported) -> str | None:
    """The model snapshot a call ran, as its client reported it: ``requested_model_ran`` when one id matches; when none
    does, the only reported id (the client resolved an alias such as "opus"); None when no id was reported or the
    reported ids do not single one out (several matches, or several ids and no match). The id is the client's word:
    a provider that names its snapshots by date gives the date here, one that reports the alias gives the alias."""
    ids = reported_model_ids(reported)
    matches = requested_model_matches(requested, ids)
    if len(matches) == 1:
        return matches[0]
    return ids[0] if not matches and len(ids) == 1 else None
