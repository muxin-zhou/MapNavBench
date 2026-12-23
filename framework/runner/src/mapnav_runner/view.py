"""``./mapnav view RUN``: one static HTML page of a run, the same page for every harness (mip_nav, MapGPT, the
reference bounds): the outcome and the cost, the map with the true trajectory on it, and per step its views, its model
calls (the prompt each one read, its tokens and cost) and its tool calls and actions, from the run's own records.
Evaluation side: it reads the run folder after the run, truth included (the trajectory), and sends nothing anywhere.

The page holds everything it shows (pictures as data: URIs, no script, no outside link), so it opens offline and
can be mailed: it draws at most ``--max-pictures`` pictures and ``PICTURE_BYTES`` of them, and names how many more are
in the folder. ``--otlp FILE`` also writes the trip's spans as OTLP/JSON for an OpenTelemetry trace viewer
(``mapnav_agent.event_spans.otlp_json``).

RUN is a run folder (``report.json``, ``method/``, ``evaluation/``) or a method's own folder (``events.jsonl``). The
page goes BESIDE the run folder (``<run>.view.html``), never into it: its manifest lists the folder exactly, and a run
with one file more is refused by every comparison (``run_manifest.verify``)."""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .run_manifest import beside, enclosing_run
from .run_records import read_json, read_jsonl, success_summary

COMMAND = "view"
PAGE_SUFFIX = ".view.html"              # the page is <run folder><PAGE_SUFFIX>, beside the run folder
THUMB_PX, MAP_PX = 320, 1100            # the longest side of a view's and of the map's picture on the page
TEXT_CHARS = 20000                      # the most of one prompt or reply the page shows (the rest is named)
MAX_PICTURES = 200                      # the views and tool pictures a page draws by default (the map is extra)
PICTURE_BYTES = 15 * 1024 * 1024        # and the most bytes of them (base64), so the page stays small enough to mail


class ViewRefused(ValueError):
    """A folder that is no run."""


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help="one static HTML page of a run: map, trajectory, per-step views, calls, cost")
    p.add_argument("run", metavar="RUN")
    p.add_argument("--out", metavar="FILE", help=f"the page (default: <run folder>{PAGE_SUFFIX}, beside it); never "
                   "inside a run folder")
    p.add_argument("--otlp", metavar="FILE", help="also write the trip's spans as OTLP/JSON (never inside a run folder)")
    p.add_argument("--max-pictures", metavar="N", type=int, default=MAX_PICTURES,
                   help=f"the views and tool pictures the page draws (default {MAX_PICTURES})")


def outside_run(out: Path, code: str, default: Path, refused: type = None) -> Path:
    """``out``, refused (``<code>``, as ``refused``: ViewRefused by default) when it lies in a run folder: a file there
    takes the run out of every comparison."""
    inside = enclosing_run(out.parent)
    if inside is not None:
        raise (refused or ViewRefused)(f"{code}: {out} is inside the run folder {inside}, whose manifest.json lists its files "
                          "exactly; a file written there makes ./mapnav compare refuse the run. Fix: give a path "
                          f"outside it, or leave the option out (default: {default})")
    return out


def run(args) -> int:
    from .exits import say_refused
    try:
        folders = Folders.of(Path(args.run))
        default = beside(folders.run, PAGE_SUFFIX)
        out = outside_run(Path(args.out), "VIEW_INSIDE_RUN", default) if args.out else default
        otlp = outside_run(Path(args.otlp), "VIEW_INSIDE_RUN", default) if args.otlp else None
        out.write_text(page(folders, max_pictures=args.max_pictures), encoding="utf-8")
        if otlp is not None:
            from mapnav_agent.event_spans import otlp_json
            otlp.write_text(json.dumps(otlp_json(folders.events, folders.harness), indent=1),
                                       encoding="utf-8")
    except (OSError, ValueError) as exc:
        return say_refused(exc)
    print(out)
    return 0


class Folders:
    """What the page reads: the run folder, the method's folder and its events, report.json when there is one; and
    the pictures the page draws (``pictures``)."""

    def __init__(self, run: Path, method: Path, events: list, report: dict):
        self.run, self.method, self.events, self.report = run, method, events, report
        self.pictures = Pictures(MAX_PICTURES)

    @classmethod
    def of(cls, path: Path) -> "Folders":
        method = path / "method" if (path / "method" / "events.jsonl").is_file() else path
        if not (method / "events.jsonl").is_file():
            raise ViewRefused(f"VIEW_NO_RUN: {path} holds no events.jsonl (nor method/events.jsonl); give a run "
                              "folder or a method's folder")
        events = read_jsonl(method / "events.jsonl", cut_ok=True)
        if not events:
            raise ViewRefused(f"VIEW_NO_RUN: {method / 'events.jsonl'} is empty; the method wrote no event")
        return cls(path, method, events, read_json(path / "report.json", default={}))

    @property
    def harness(self) -> str:
        start = self.start
        return str(start.get("harness") or self.report.get("harness_name") or "harness")

    @property
    def start(self) -> dict:
        return next((r.get("data") or {} for r in self.events if r.get("kind") == "trip_start"), {})

    @property
    def end(self) -> dict:
        return next((r.get("data") or {} for r in reversed(self.events) if r.get("kind") == "trip_end"), {})

    def file(self, path: Any) -> Optional[Path]:
        """A path a record names: as written when absolute, else under the method's folder; an absolute path that is
        gone (the run folder was copied or moved) is tried again under the method's folder, from the last part named
        as that folder on; None if it is not there."""
        if not path:
            return None
        p = Path(str(path))
        tries = [p] if p.is_absolute() else [self.method / p]
        if p.is_absolute():
            parts = p.parts
            tries += [self.method.joinpath(*parts[i + 1:]) for i in range(len(parts) - 2, -1, -1)
                      if parts[i] == self.method.name]
        return next((t for t in tries if t.is_file() or t.is_dir()), None)


# ----- pieces -------------------------------------------------------------------------------------------------------
def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def picture(path: Path, longest: int) -> Optional[tuple[str, tuple[int, int], float]]:
    """(data URI, shown size, scale) of a picture, shrunk to ``longest`` px; None if it does not open."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            scale = min(1.0, longest / max(im.size))
            if scale < 1.0:
                im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=82)
    except (OSError, ValueError):
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), im.size, scale


class Pictures:
    """The views and tool pictures one page draws: each file once, at most ``limit`` of them and ``PICTURE_BYTES`` of
    data; ``left`` holds the files it did not draw."""

    def __init__(self, limit: int):
        self.limit, self.drawn, self.bytes, self.left = limit, set(), 0, set()

    def uri(self, path: Path) -> Optional[str]:
        """The data URI of a picture not drawn yet, or None (drawn already, past the cap, or it does not open)."""
        if path in self.drawn:
            return None
        if len(self.drawn) >= self.limit or self.bytes >= PICTURE_BYTES:
            self.left.add(path)
            return None
        shown = picture(path, THUMB_PX)
        if shown is None:
            return None
        self.drawn.add(path)
        self.bytes += len(shown[0])
        return shown[0]


def _number(value: Any, digits: int = 4) -> str:
    if isinstance(value, bool) or value is None:
        return "-" if value is None else str(value)
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def cost_table(usage: Mapping) -> str:
    keys = ("calls", "errors", "input_tokens", "cache_read_tokens", "output_tokens", "cost_usd", "elapsed_s")
    head = "".join(f"<th>{_e(k)}</th>" for k in ("role", *keys))
    rows = "".join(f"<tr><td>{_e(role)}</td>" + "".join(f"<td>{_e(_number((t or {}).get(k)))}</td>" for k in keys)
                   + "</tr>" for role, t in usage.items())
    return f"<table><tr>{head}</tr>{rows}</table>" if usage else "<p class=muted>no usage recorded</p>"


def trajectory(folders: Folders) -> list:
    traj = folders.run / "evaluation" / "trace" / "trajectory.jsonl"
    return [(float(r["x"]), float(r["y"])) for r in read_jsonl(traj, missing_ok=True)
            if isinstance(r.get("x"), (int, float)) and isinstance(r.get("y"), (int, float))]


def _polyline(points: Sequence, colour: str) -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    ends = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{c}"/>'
                   for (x, y), c in ((points[0], "var(--start)"), (points[-1], "var(--end)")))
    return f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="3"/>{ends}'


def map_section(folders: Folders) -> str:
    """The map the method had, the true trajectory drawn on it through the level's warp (``run_map.RunMap``); without
    a warp, the trajectory in world metres beside the map as sent."""
    path = trajectory(folders)
    on_map = None
    if folders.report.get("inputs") and path:
        try:
            from .run_map import RunMap
            run_map = RunMap(folders.report)
            on_map = (Path(folders.report["inputs"]["map"]), run_map.to_px(path).tolist())
        except (OSError, KeyError, TypeError, ValueError):
            on_map = None
    parts = []
    if on_map is not None:
        shown = picture(on_map[0], MAP_PX)
        if shown is not None:
            uri, (w, h), scale = shown
            pts = [(x * scale, y * scale) for x, y in on_map[1]]
            parts.append(f'<svg class=map viewBox="0 0 {w} {h}" width="{w}"><image href="{uri}" width="{w}" '
                         f'height="{h}"/>{_polyline(pts, "var(--path)")}</svg>')
    if not parts:
        sent = sorted((folders.method / "inputs").glob("map*.png")) if (folders.method / "inputs").is_dir() else []
        for p in sent[:1]:
            shown = picture(p, MAP_PX)
            if shown:
                parts.append(f'<figure><img src="{shown[0]}" alt="the map as sent"><figcaption>the map as sent'
                             f'</figcaption></figure>')
        if path:
            xs, ys = [p[0] for p in path], [p[1] for p in path]
            span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
            k = 600 / span
            pts = [((x - min(xs)) * k + 20, (max(ys) - y) * k + 20) for x, y in path]
            w, h = (max(xs) - min(xs)) * k + 40, (max(ys) - min(ys)) * k + 40
            parts.append(f'<figure><svg class=map viewBox="0 0 {w:.0f} {h:.0f}" width="{w:.0f}">'
                         f'{_polyline(pts, "var(--path)")}</svg><figcaption>the true trajectory, world metres '
                         f'(x right, y up; {span:.1f} m across); no warp to draw it on the map</figcaption></figure>')
        else:
            parts.append("<p class=muted>no true trajectory in this folder (evaluation/trace/trajectory.jsonl)</p>")
    return "<section><h2>Map and trajectory</h2>" + "".join(parts) + "</section>"


def _text_of(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    more = len(text) - TEXT_CHARS
    return _e(text[:TEXT_CHARS]) + (f"\n[... {more} more characters in {path.name}]" if more > 0 else "")


def call_block(folders: Folders, start: Mapping, end: Optional[Mapping]) -> str:
    data, done = start.get("data") or {}, (end or {}).get("data") or {}
    usage = done.get("usage") or {}
    ok = "pending" if end is None else ("ok" if done.get("ok") else f"failed: {(done.get('error') or {}).get('type')}")
    took = None if end is None else round(float(end.get("elapsed_s", 0)) - float(start.get("elapsed_s", 0)), 2)
    head = (f"<b>model call</b> {_e(start.get('role'))} &middot; {_e(ok)} &middot; {_e(took)} s &middot; in "
            f"{_e(_number(usage.get('input_tokens')))} / out {_e(_number(usage.get('output_tokens')))} tokens &middot; "
            f"{_e(_number(usage.get('cost_usd')))} USD &middot; channels {_e(', '.join(data.get('channels') or []))}")
    body = []
    record = folders.file(done.get("record"))
    if record is not None and record.is_dir():
        for f in sorted(record.iterdir()):
            if f.suffix in (".txt", ".md") and f.is_file():
                body.append(f"<details><summary>{_e(f.name)}</summary><pre>{_text_of(f)}</pre></details>")
    return f"<div class=call>{head}{''.join(body)}</div>"


def pictures_block(folders: Folders, paths: Sequence) -> str:
    """A tool result's pictures (each file once on the page, within its cap: ``Folders.pictures``)."""
    cells = []
    for path in paths:
        p = folders.file(path)
        uri = folders.pictures.uri(p) if p is not None and p.is_file() else None
        if uri:
            cells.append(f'<figure><img src="{uri}" alt="{_e(p.name)}"><figcaption>{_e(p.name)}</figcaption></figure>')
    return f"<div class=views>{''.join(cells)}</div>" if cells else ""


def views_block(folders: Folders, row: Mapping) -> str:
    cells = []
    for view in (row.get("data") or {}).get("views") or []:
        p = folders.file(view.get("path"))
        label = f"{view.get('view_id')} ({_number(view.get('bearing_deg'), 3)} deg)"
        if p is None or not p.is_file():
            cells.append(f"<figure class=muted>{_e(label)}: picture not in the folder</figure>")
            continue
        uri = folders.pictures.uri(p)
        if uri:
            cells.append(f'<figure><img src="{uri}" alt="{_e(label)}"><figcaption>{_e(label)}</figcaption></figure>')
    return f"<div class=views>{''.join(cells)}</div>"


def _short(value: Any, chars: int = 160) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return text if len(text) <= chars else text[:chars] + " ..."


def steps_section(folders: Folders) -> str:
    """One block per step (``stop_id``; the trip's own rows first): its rows in order, a model call with its end, a
    tool call with its result (its value and pictures: what a harness that writes no ``views`` row, mip_nav, shows)."""
    by_seq = {r.get("seq"): r for r in folders.events}
    ends = {r.get("cause"): r for r in folders.events if r.get("phase") == "end" or r.get("kind") == "tool_result"}
    groups: dict = {}
    for row in folders.events:
        groups.setdefault(row.get("stop_id"), []).append(row)
    blocks = []
    for stop, rows in sorted(groups.items(), key=lambda kv: (kv[0] is not None, kv[0] or 0)):
        items = []
        for row in rows:
            kind, phase = row.get("kind"), row.get("phase")
            data = row.get("data") or {}
            if kind == "model_call" and phase == "start":
                items.append(call_block(folders, row, ends.get(row.get("seq"))))
            elif kind == "views":
                items.append(views_block(folders, row))
            elif kind == "tool_call":
                answer = ends.get(row.get("seq")) or {}
                result, extra = answer.get("data") or {}, answer.get("x") or {}
                value = f" {_e(_short(extra['value']))}" if extra.get("value") is not None else ""
                items.append(f"<div class=tool><b>tool</b> {_e(data.get('tool'))} {_e(_short(data.get('args')))}"
                             f"{' by ' + _e(extra['by']) if extra.get('by') else ''}"
                             f" &rarr; {_e(result.get('status', 'no result'))}"
                             f"{' (' + _e(result.get('code')) + ')' if result.get('code') else ''}{value}"
                             f"{pictures_block(folders, result.get('images') or [])}</div>")
            elif kind == "action" and phase == "start":
                result = (ends.get(row.get("seq")) or {}).get("data") or {}
                items.append(f"<div class=act><b>action</b> {_e(data.get('action'))} &rarr; "
                             f"{_e(result.get('outcome'))} walked {_e(_number(result.get('walked_m'), 3))} m, "
                             f"turned {_e(_number(result.get('turned_deg'), 3))} deg</div>")
            elif kind in ("model_call", "action", "tool_result", "trip_start", "trip_end"):
                continue
            else:
                cause = by_seq.get(row.get("cause"))
                items.append(f"<div class=row>{_e(kind)}{' (answers ' + _e(cause.get('kind')) + ')' if cause else ''}"
                             f": {_e(_short(data))}</div>")
        title = "the trip" if stop is None else f"step {stop}"
        blocks.append(f"<details{' open' if len(groups) <= 12 else ''}><summary>{_e(title)} &middot; {len(rows)} "
                      f"rows</summary>{''.join(items)}</details>")
    return "<section><h2>Steps</h2>" + "".join(blocks) + "</section>"


def summary_section(folders: Folders) -> str:
    start, end, report = folders.start, folders.end, folders.report
    record = read_json(folders.run / "evaluation" / "episode_record.json", default={})
    success = success_summary(report.get("evaluation") or {}).get("success")
    facts = [("harness", f"{folders.harness} {start.get('harness_version') or ''}"), ("setting", start.get("setting")),
             ("episode", report.get("episode_id") or (record.get("ids") or {}).get("episode_id")),
             ("termination", end.get("termination")), ("declared arrival", end.get("declared_arrival")),
             ("success", success if success is not None else (record.get("outcome") or {}).get("success")),
             ("wall s", end.get("wall_s")), ("status", report.get("status")),
             ("trace id", ((folders.events[0].get("otel") or {}).get("trace_id")))]
    usage = end.get("usage_by_role") or read_json(folders.method / "result.json", default={}).get("usage_by_role") or {}
    costs = [(t or {}).get("cost_usd") for t in usage.values()]
    total = sum(c for c in costs if isinstance(c, (int, float)))
    dl = "".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in facts if v not in (None, ""))
    return (f"<section><h2>Run</h2><dl>{dl}<dt>cost USD</dt><dd>{_e(_number(total))}"
            f"{' (some calls unpriced)' if any(c is None for c in costs) else ''}</dd></dl>"
            f"<h3>Cost by role</h3>{cost_table(usage)}</section>")


STYLE = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6b66;--line:#ddd9cf;--card:#fff;--path:#d0361f;--start:#1f7a3a;--end:#2346c8}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ecebe6;--muted:#9a998f;--line:#3a3934;--card:#201f1c;
--path:#ff6b4f;--start:#4fc46e;--end:#7d95ff}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1180px;padding:16px}
h1{font-size:22px}h2{font-size:18px;border-bottom:1px solid var(--line);padding-bottom:4px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:2px 16px}dt{color:var(--muted)}dd{margin:0}
table{border-collapse:collapse;font-size:13px;display:block;overflow-x:auto}td,th{border:1px solid var(--line);
padding:3px 8px;text-align:right}th:first-child,td:first-child{text-align:left}
details{background:var(--card);border:1px solid var(--line);border-radius:6px;margin:6px 0;padding:6px 10px}
summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;word-break:break-word;font-size:12px;max-height:420px;
overflow:auto}.call,.tool,.act,.row{margin:6px 0;font-size:13px}.muted{color:var(--muted)}
.views{display:flex;flex-wrap:wrap;gap:8px}figure{margin:4px}figure img{max-width:100%;display:block}
figcaption{font-size:12px;color:var(--muted)}svg.map{max-width:100%;height:auto;display:block}
"""


def page(folders: Folders, max_pictures: int = MAX_PICTURES) -> str:
    title = f"{folders.harness} run {folders.report.get('run_name') or folders.run.name}"
    folders.pictures = Pictures(max_pictures)
    steps = steps_section(folders)
    left = len(folders.pictures.left)
    more = (f"<p class=muted>{left} more pictures are not drawn (at most {max_pictures} pictures and "
            f"{PICTURE_BYTES // (1024 * 1024)} MB a page; --max-pictures); they are in {_e(folders.method)}</p>"
            if left else "")
    return ("<!doctype html><html lang=en><head><meta charset=utf-8>"
            "<meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>{_e(title)}</title><style>{STYLE}</style></head><body><h1>{_e(title)}</h1>"
            f"{summary_section(folders)}{map_section(folders)}{more}{steps}</body></html>")


__all__ = ["COMMAND", "Folders", "MAX_PICTURES", "PAGE_SUFFIX", "Pictures", "ViewRefused", "add_parser",
           "outside_run", "page", "run"]
