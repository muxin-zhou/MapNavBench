"""The seat registry: every seat a harness can reach a model through, in one module-level table (``SEATS``).

A seat entry states what holds of the seat before any run: its product and wire, whether it runs a client binary
(then it is pinned by sha256 and version, ``pins``), whether it is opt-in (an API seat: never a default), and, for a
framework seat, the gateway class that runs it (``mapnav_agent.gateways``, by dotted path so this module imports no
gateway). The framework's frontier backends (``gateways.BACKENDS``) are the registered seats with ``backend`` set; MIP's
seats (mip_nav) are entered with origin "mip" and no gateway, since they run in MIP's interpreter.

``register(spec)`` adds a seat (the hook the plug-in mechanism, ``mapnav_eval.extensions`` group ``map2world.seats``,
is to call; that group is listed and recorded only for now, ``extensions.LISTED_ONLY``);
a second seat of one name is refused (SEAT_DUPLICATE).
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Callable

from .record import SeatRecord


class SeatRefused(ValueError):
    """A seat request the registry refuses: the message starts with its code, says the problem and the fix."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class SeatSpec:
    """One seat. ``gateway``: "module:Class" of its framework gateway, None for a seat run elsewhere (MIP's);
    ``backend``: entered in ``gateways.BACKENDS`` (a frontier backend a run's ``--backend ROLE=<name>`` names);
    ``cli``: it runs a client binary (pinned); ``opt_in``: never chosen by default; ``origin``: framework or mip."""
    name: str
    product: str
    wire: str
    gateway: str | None = None
    backend: bool = False
    cli: bool = False
    opt_in: bool = False
    origin: str = "framework"
    # the CLI a CLI seat runs when the run hands it none: a path, or a name found on PATH (None: a client of its own,
    # which its harness may name in its contract's ``seat_clients``; ``identity.client_path``)
    default_cli: str | None = None

    def load(self) -> type:
        """The gateway class (SEAT_NO_GATEWAY for a seat run outside the framework)."""
        if self.gateway is None:
            raise SeatRefused("SEAT_NO_GATEWAY", f"seat {self.name!r} runs outside the framework ({self.origin}); "
                                                 f"it has no framework gateway to make")
        module, _, name = self.gateway.partition(":")
        return getattr(import_module(module), name)

    def record(self, *, tool_surface: str, session_policy: str, client: dict | None = None,
               price_row: str | None = None) -> SeatRecord:
        """This seat's record for one role of a run: the harness states the tool surface and session policy (checked by
        the record: SEAT_RECORD)."""
        return SeatRecord(seat=self.name, product=self.product, wire=self.wire, tool_surface=tool_surface,
                          session_policy=session_policy, origin=self.origin, client=client, price_row=price_row)


GW = "mapnav_agent.gateways"
HOME_BIN = Path.home() / ".local" / "bin"       # where the framework's CLI gateways find their CLI by default
SEATS: dict[str, SeatSpec] = {}
_listeners: list[Callable[[SeatSpec], None]] = []


def register(spec: SeatSpec) -> SeatSpec:
    """Add a seat; SEAT_DUPLICATE when its name is taken. A backend seat also enters ``gateways.BACKENDS`` once the
    gateways are imported (``on_register``)."""
    if spec.name in SEATS:
        raise SeatRefused("SEAT_DUPLICATE", f"a seat named {spec.name!r} is registered already "
                                            f"({SEATS[spec.name].product}); give the new seat another name")
    SEATS[spec.name] = spec
    for listener in _listeners:
        listener(spec)
    return spec


def on_register(listener: Callable[[SeatSpec], None]) -> None:
    """Call ``listener`` for every seat registered from now on (the gateways keep BACKENDS in step this way)."""
    _listeners.append(listener)


def seat(name: str) -> SeatSpec:
    """The registered seat of this name; SEAT_UNKNOWN otherwise."""
    if name not in SEATS:
        raise SeatRefused("SEAT_UNKNOWN", f"no seat named {name!r}; registered: {sorted(SEATS)}")
    return SEATS[name]


def backends() -> dict[str, SeatSpec]:
    """The seats that are framework frontier backends, in registration order."""
    return {name: spec for name, spec in SEATS.items() if spec.backend}


for _spec in (
    # The framework's frontier backends (gateways.BACKENDS): their names and classes as before the seat layer.
    SeatSpec("claude", "Claude Code CLI", "cli-subprocess (claude -p, stream-json)",
             f"{GW}.claude_cli:ClaudeCLIGateway", backend=True, cli=True, default_cli=str(HOME_BIN / "claude")),
    SeatSpec("codex", "Codex CLI", "cli-subprocess (codex exec --json)", f"{GW}.codex_cli:CodexCLIGateway",
             backend=True, cli=True, default_cli=str(HOME_BIN / "codex")),
    SeatSpec("jev", "TypeSafe System One API (Jev)", "system-one http-json", f"{GW}.jev:JevGateway", backend=True),
    # API seats: opt-in, never a default; made by name (``seats.make``), tested against a local fake server only.
    SeatSpec("anthropic_api", "Anthropic Messages API", "anthropic-messages http-json",
             "mapnav_agent.seats.api:AnthropicMessagesGateway", opt_in=True),
    SeatSpec("openai_api", "OpenAI-compatible Chat Completions API (OpenAI, vLLM, Ollama)", "openai-chat http-json",
             "mapnav_agent.seats.api:OpenAIChatGateway", opt_in=True),
    # Offline seats: a script's replies (tests), and a run's recorded replies served again.
    SeatSpec("scripted", "scripted replies (offline)", "in-process", "mapnav_agent.testing.gateways:ScriptedGateway"),
    SeatSpec("replay", "a run's recorded replies, served again (offline)", "in-process",
             "mapnav_agent.seats.replay:ReplayGateway"),
    # The decision models (mapnav_toolkit.decisions): one HTTP client, a typed question per request.
    SeatSpec("system_one", "System One API (decision models: TypeSafe, Liquid AI)", "system-one http-json"),
    # MIP's seats, run by mip_nav in MIP's interpreter (record.from_mip bridges their record). Handed no CLI, MIP's
    # Codex seat runs the `codex` on PATH and its Agent SDK seat the CLI bundled in the SDK (mip.harnesses.*), which
    # mip_nav's contract names (``seat_clients``).
    # Their product and wire are MIP's own Harness declarations (mip/harnesses/*.py: a test holds them equal); a run
    # whose MIP record is missing records these.
    SeatSpec("mip:cc", "Claude Agent SDK", "anthropic-messages", cli=True, origin="mip"),
    SeatSpec("mip:codex", "Codex CLI", "openai-chat", cli=True, origin="mip", default_cli="codex"),
    SeatSpec("mip:mini", "mini-swe-agent", "litellm", origin="mip"),
):
    register(_spec)
