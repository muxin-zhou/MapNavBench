"""A finished run drawn on its map (evaluation side). What every harness's figure of a run starts from: the run's node
table, the frame its places were made in (the warp the table names, or the level's drawing) and the map image the
method had (``RunMap``: world -> map pixels), and the plain picture the harnesses' plot_run tools draw on (``Figure``: the map cropped around what is drawn, the drawing primitives
they share, the caption under the map, and the run's success in words for it, ``success_words``). What a harness
draws on top is its own.
"""
from __future__ import annotations

from pathlib import Path

from . import truth
from .run_records import read_json, success_summary

RED, BLUE, GREEN, GREY, ORANGE, PURPLE = (220, 30, 30), (40, 90, 230), (20, 160, 60), (90, 90, 90), (245, 140, 0), \
    (130, 60, 200)
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
MARGIN_PX = 40                                       # map pixels kept around what a figure shows
HALO = {"stroke_width": 2, "stroke_fill": WHITE}     # text outlined in white, readable on the map


class RunMap:
    """A run's map, from its report: the node table (``nodes_world_file``), the frame its places were made in and the
    map image the method had (``inputs.map``). A table says how its nodes were placed (its ``frame``,
    ``inputs.node_table``): through the warp it names, or through the level's drawing (``truth.frame``), and the figure
    goes through that same frame (``frame``): a path lies where the run's places were told, and a node is drawn at
    its own point (``node_px``). On a sketch the drawing tells a place elsewhere than the warp does: a table placed through
    the drawing and drawn through the warp showed a sketch's nodes off their points (the clean round, the second
    reviewer's note 82). A table placed through a drawing needs the report's episode (``config.episode_id``) and this
    machine's level to be the table's (``inputs.table_frame``); else the map is refused (ValueError), never drawn
    through another mapping. A run on a map-only level (``inputs.Inputs.level``) has no node table: it goes through
    the warp the report names (``level_warp_file``), and it has no nodes."""

    def __init__(self, report: dict):
        from PIL import Image
        table = report.get("nodes_world_file")
        self.nodes_world = read_json(table) if table else None
        self.warp = truth.load_warp(self.nodes_world["warp"] if self.nodes_world else report["level_warp_file"])
        self.frame = self._frame(report)
        self.image = Image.open(report["inputs"]["map"]).convert("RGB")

    def _frame(self, report: dict):
        """The frame the figure goes through: the warp, or the level's drawing for a node table placed through it."""
        if not self.nodes_world or self.nodes_world.get("frame") != "drawing":
            return self.warp
        from . import inputs
        episode = (report.get("config") or {}).get("episode_id")
        if not episode:
            raise ValueError("the run's node table was placed through its level's drawing and its report names no "
                             "episode (config.episode_id): the level's frame cannot be found, and the warp alone is "
                             "another mapping")
        area, level, _split = inputs.parse_episode_id(episode)
        return inputs.table_frame(self.nodes_world, area, level)

    def to_px(self, pts):
        """World points -> map pixels, an (n, 2) array, through the run's frame (a drawing: where it draws them,
        ``LevelDrawing.told_px``)."""
        import numpy as np
        pts = np.asarray(pts, dtype=float)
        if self.frame is self.warp:
            return np.atleast_2d(self.warp.world_to_map(pts))
        return np.atleast_2d(self.frame.told_px(pts))

    def node_px(self) -> dict:
        """Topology node id -> its map pixel: its own drawn point where the table keeps the node's map fractions
        (``fx``, ``fy``: the tables since the clean round), else its world position sent back through the run's frame
        (a table of before; at a point where a sketch draws several places as one, that can lie some pixels off the
        point); none without a node table."""
        if not self.nodes_world:
            return {}
        import numpy as np
        size = np.asarray(self.warp.map_size_px, dtype=float)
        return {k: (np.array([v["fx"], v["fy"]], dtype=float) * size if "fx" in v and "fy" in v
                    else self.to_px([[v["x"], v["y"]]])[0]) for k, v in self.nodes_world["nodes"].items()}


def font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


class Figure:
    """The map cropped to ``focus`` (map pixels) with MARGIN_PX around it and scaled by ``scale``. ``near``: the
    nodes of ``node_px`` inside that box; ``extend``: points the crop takes in as well, after ``near`` was chosen."""

    def __init__(self, run_map: RunMap, focus, scale: float, node_px: dict, extend=()):
        import numpy as np
        from PIL import Image, ImageDraw
        image = run_map.image
        lo, hi = focus.min(axis=0) - MARGIN_PX, focus.max(axis=0) + MARGIN_PX
        self.near = {k: p for k, p in node_px.items() if np.all(p >= lo) and np.all(p <= hi)}
        for p in extend:
            lo, hi = np.minimum(lo, p - MARGIN_PX), np.maximum(hi, p + MARGIN_PX)
        lo = np.maximum(lo, 0).astype(int)
        hi = np.minimum(hi, [image.width - 1, image.height - 1]).astype(int)
        crop = image.crop((lo[0], lo[1], hi[0], hi[1]))
        self.crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.LANCZOS)
        self.draw = ImageDraw.Draw(self.crop)
        self.lo, self.scale = lo, scale
        self.small, self.big = font(max(12, int(5 * scale))), font(max(14, int(6 * scale)))

    def xy(self, p) -> tuple:
        """A map pixel -> its place on the figure."""
        return float((p[0] - self.lo[0]) * self.scale), float((p[1] - self.lo[1]) * self.scale)

    def outlines(self, rings, colour=GREEN, width: int = 3) -> None:
        for ring in rings:
            self.draw.polygon([self.xy(p) for p in ring], outline=colour, width=width)

    def line(self, pts, colour, width: int = 3) -> None:
        self.draw.line([self.xy(p) for p in pts], fill=colour, width=width)

    def dashed(self, a, b, colour, width: int = 3, steps: int = 24) -> None:
        """A dashed line between two places on the figure."""
        for i in range(0, steps, 2):
            u, v = i / steps, (i + 1) / steps
            self.draw.line([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u,
                            a[0] + (b[0] - a[0]) * v, a[1] + (b[1] - a[1]) * v], fill=colour, width=width)

    def nodes(self, goal_nodes) -> None:
        """The nodes near what is shown, labelled; the goal's in green."""
        for name, p in self.near.items():
            c = self.xy(p)
            colour = GREEN if name in goal_nodes else GREY
            self.draw.ellipse([c[0] - 5, c[1] - 5, c[0] + 5, c[1] + 5], fill=colour, outline=WHITE)
            self.draw.text((c[0] + 7, c[1] - 7), name, fill=colour, font=self.small, **HALO)

    def start_end(self, traj_px) -> None:
        """The trajectory's start (a white disc) and end (a black cross)."""
        s, e = self.xy(traj_px[0]), self.xy(traj_px[-1])
        self.draw.ellipse([s[0] - 7, s[1] - 7, s[0] + 7, s[1] + 7], fill=WHITE, outline=BLACK, width=2)
        self.draw.line([e[0] - 8, e[1] - 8, e[0] + 8, e[1] + 8], fill=BLACK, width=4)
        self.draw.line([e[0] - 8, e[1] + 8, e[0] + 8, e[1] - 8], fill=BLACK, width=4)

    def save(self, lines, out: Path) -> tuple:
        """The figure with the caption lines under the map, written to ``out``; returns its size."""
        from PIL import Image, ImageDraw
        pad = 6
        box_h = len(lines) * (self.big.size + 4) + 2 * pad
        canvas = Image.new("RGB", (self.crop.width, self.crop.height + box_h), WHITE)
        canvas.paste(self.crop, (0, 0))
        caption = ImageDraw.Draw(canvas)
        for i, text in enumerate(lines):
            caption.text((pad, self.crop.height + pad + i * (self.big.size + 4)), text, fill=BLACK, font=self.big)
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out)
        return canvas.size


def success_words(evaluation) -> str:
    """A report's success columns in words, for a caption: the headline zone's ``success`` and the outer zone's
    column, each with its radius when the report records the zones (``run_records.success_summary``)."""
    columns = success_summary(evaluation)
    zones = columns["success_zones"] or {}

    def radius(key: str) -> str:
        return f" {zones[key]:g} m" if key in zones else ""
    return (f"success{radius('headline_m')}: {columns['success']}, outer zone{radius('outer_m')}: "
            f"{columns['success_outer_zone']}")


def main(plot, doc: str, argv=None) -> int:
    """A harness's plot_run command line, ``RUN_DIR [--out PNG] [--scale 3]``: prints what ``plot(run_dir, out,
    scale)`` returns, as JSON (``out`` by default RUN_DIR/trajectory_on_map.png)."""
    import json
    from .exits import RefusingParser
    parser = RefusingParser(description=doc.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--out")
    parser.add_argument("--scale", type=float, default=3.0)
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    print(json.dumps(plot(run_dir, Path(args.out) if args.out else run_dir / "trajectory_on_map.png", args.scale)))
    return 0
