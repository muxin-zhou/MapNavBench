"""The one re-run of a class-D episode: ``./mapnav run ... --rerun-of RUN_FOLDER`` (MAINTAINING.md rules 3.16, 7.11).

An episode lost to class D (the infrastructure's failure, such as a model provider's own failure: rule 3.16) counts
for no method and may be re-run ONCE. ``mapnav_eval.score.pair_records`` accepts a re-run's record when its
``outcome.rerun`` is true and its ``outcome.supersedes`` names the run_id of the class-D record it replaces, a record
of the same harness, row, episode, seed, repeat, setting, map level and trip that is not a re-run itself; this module
is the runner's side, which writes those two fields.

``superseded`` reads the superseded run (``--rerun-of``: its folder) when the run is resolved (``episode.make_spec``)
and refuses, before any run folder exists, unless:
- the folder is a finalized run (``run_manifest.verify``) with a scored record (``evaluation/episode_record.json``)
  the record schema accepts;
- that record is class D with acceptable evidence (``mapnav_eval.episode_end.check_d_evidence``: a type on the D
  list, with its trace file);
- it is of the same harness, episode, setting and repeat as the new run (pairing joins on them; the seed and the
  map level follow from the episode);
- it ran under the new run's cap table (``mapnav_eval.run_config.cap_table``), read from the scoring meta beside its
  record as a row reads it (``mapnav_eval.score.record_cap_table``): a
  re-run replaces an episode of its own row, and a row's runs share one cap table; a run whose meta records none
  (made before run rules were recorded) is refused too;
- it is not itself a re-run (at most one re-run per episode) and no other run of the same harness under its runs
  folder has re-run it already (a run folder whose config.json names it in ``rerun_of``, whatever that run's
  outcome: an attempt counts, so a crashed re-run is never followed by a second one).
``check_identity`` then refuses, also before the run folder exists, a re-run whose row identity
(``mapnav_eval.score.ROW_IDENTITY_KEYS``: config, perception, skill library, camera rig) differs from the superseded
record's: a re-run replaces an episode of its row, never of another configuration.

The re-run's record carries ``outcome.rerun`` true and ``outcome.supersedes`` (``scoring.run_fields``), and its
config.json and report.json ``rerun_of`` ({run_folder, run_id}). The superseded run's folder is never changed: it
stays finalized, and pairing drops its record when it is given the re-run's.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

from .run_records import read_json

FLAG = "--rerun-of"
FIELD = "rerun_of"                       # config.json's and report.json's {run_folder, run_id}
RECORD = Path("evaluation") / "episode_record.json"
CONFIG = "config.json"


def superseded(folder, *, harness: str, episode_id: str, setting: str, repeat: int, cap_table: Mapping,
               runs=()) -> dict:
    """{run_folder, run_id} of the class-D run ``folder`` that a new run of (``harness``, ``episode_id``, ``setting``,
    ``repeat``) under the cap table ``cap_table`` (``mapnav_eval.run_config.cap_table`` of its resolved caps and walk
    cap rule) may re-run (module text); ValueError, in one line, for any other. ``runs``: further folders of this
    harness's runs searched for an earlier re-run of it (the machine's, where the new run goes), besides the superseded
    run's own parent folder."""
    from mapnav_eval.episode_end import check_d_evidence
    from mapnav_eval.run_config import cap_table_words
    from mapnav_eval.score import record_cap_table, scoring_meta_index, validate
    from .run_manifest import verify
    run = Path(folder).resolve()
    where = f"{FLAG} {folder}"
    if not run.is_dir():
        raise ValueError(f"{where}: not a run folder")
    unsealed = verify(run)
    if unsealed:
        raise ValueError(f"{where}: not a finalized run ({unsealed})")
    try:
        record = read_json(run / RECORD)
    except FileNotFoundError:
        raise ValueError(f"{where}: no scored record ({RECORD}): only a scored class-D episode is re-run") from None
    errors = validate(record)
    if errors:
        raise ValueError(f"{where}: its record does not validate ({errors[0]})")
    ids, outcome = record["ids"], record["outcome"]
    if record.get("failure_class") != "D":
        raise ValueError(f"{where}: its record is class {record.get('failure_class')!r}, not D: only an episode lost "
                         "to the infrastructure (class D) is re-run, once (a method's own failure, class C, stands)")
    why = check_d_evidence(record.get("failure"))
    if why:
        raise ValueError(f"{where}: its class-D record has no acceptable evidence ({why})")
    if outcome.get("rerun"):
        raise ValueError(f"{where}: it is itself a re-run (of {outcome.get('supersedes')!r}): a class-D episode is "
                         "re-run at most once; a re-run that ends class D too is lost for every method")
    asked = {"harness": harness, "episode": episode_id, "setting": setting, "repeat": repeat}
    found = {"harness": ids.get("method"), "episode": ids.get("episode_id"), "setting": ids.get("setting"),
             "repeat": ids.get("repeat")}
    differ = [f"{k} {found[k]!r} (this run: {asked[k]!r})" for k in asked if found[k] != asked[k]]
    if differ:
        raise ValueError(f"{where}: another episode of another row: its " + ", ".join(differ))
    run_id = ids.get("run_id")
    ran = record_cap_table(record, scoring_meta_index(run / RECORD.parent))     # its meta beside its record
    if ran is None:
        raise ValueError(f"{where}: it records no cap table (no scoring meta beside its record, or run rules without "
                         "episode_caps: made before run rules were recorded), so it joins no result row and no re-run "
                         "replaces it")
    if ran != dict(cap_table):
        raise ValueError(f"{where}: another cap table: it ran under {cap_table_words(ran)}, this run would run under "
                         f"{cap_table_words(cap_table)}; a re-run replaces an episode of its own row, and a row's runs "
                         "share one cap table (owner decisions R5 and O42)")
    folders = dict.fromkeys(Path(d).resolve() for d in (run.parent, *runs))
    earlier = sorted(str(p.parent) for d in folders for p in d.glob(f"*/{CONFIG}")
                     if p.parent != run and rerun_target(p) == run_id)
    if earlier:
        raise ValueError(f"{where}: already re-run by {earlier[0]}: a class-D episode is re-run at most once")
    return {"run_folder": str(run), "run_id": run_id}


def rerun_target(config_path: Path) -> Optional[str]:
    """The run_id a run folder's config.json names as the run it re-runs (``rerun_of.run_id``), or None (not a re-run;
    the superseded run is named by its id alone). A config.json that cannot be read raises ValueError, naming it: it
    might name a re-run, and an unread one never passes for none."""
    try:
        doc = read_json(config_path)
    except OSError as exc:
        raise ValueError(f"{config_path}: unreadable ({type(exc).__name__}), so whether it re-ran the episode is "
                         "unknown") from None
    target = doc.get(FIELD) if isinstance(doc, dict) else None
    return target.get("run_id") if isinstance(target, Mapping) else None


def check_identity(rerun: Mapping, identity: Mapping) -> None:
    """ValueError unless the new run's row identity (``identity``) is the superseded record's (``rerun``: what
    ``superseded`` returned), key by key."""
    from mapnav_eval.score import IDENTITY_KEYS, record_identity
    old = record_identity(read_json(Path(rerun["run_folder"]) / RECORD))
    differ = [k for k in IDENTITY_KEYS if old.get(k) != identity.get(k)]
    if differ:
        raise ValueError(f"{FLAG} {rerun['run_folder']}: another row: its row identity differs in "
                         + ", ".join(f"{k} ({old.get(k)!r} there, {identity.get(k)!r} here)" for k in differ)
                         + "; a re-run replaces an episode of its own row")
