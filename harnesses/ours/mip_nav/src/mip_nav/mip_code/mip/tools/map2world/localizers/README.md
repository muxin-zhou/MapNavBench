# Phase-3 localizers

These are ordinary stdio MCP servers, attached by `map2world_loc_vo` and
`map2world_loc_vo_mvl`. They only answer observe targets. The cells are declared
in `outside_tools` behind `trip.LOCALIZER_WORDS_APPROVED` (`trip.localizer_refusal`
refuses them before a trip or connection while it is off). Their words were
approved for test rows on 8 Dec 2026 (O108, MAINTAINING 9.3): exactly the goldens
`map2world_loc_vo.json` and `map2world_loc_vo_mvl.json` (the `.draft.json` files
renamed, their bytes unchanged). The servers' own tool descriptions still say
DRAFT: they reach no model (the inside bridge calls the servers; the model reads
observe's targets alone).

Run a server directly in MIP's existing interpreter for integration:

```
python mip/tools/map2world/localizers/vo_dead_reckoning.py --profile sim_declared
python mip/tools/map2world/localizers/map_visual_localizer.py --url http://127.0.0.1:PORT
```

No command deploys a service or makes a model call. The MVL service is separate;
this change supplies the proxy only. `--url` overrides `MVL_BACKEND_URL`. Inside
starts children with a clean environment, so configure the server's `env` row
explicitly when using that variable. The checked-in cell has no backend address.

`$odom.trace` is `{seed, captures}`. Captures contain only the method-side
`t_s`, `x_m`, `y_m`, `yaw_rad` fields from the first observation and after each
accepted action. Repeated reads do not advance the trace. Refusals add nothing.
The seed hashes `episode_id:repeat` (SHA-256, first eight hex digits).
`Map2WorldEnv` reads these from `trip.run_info`, then same-named trip attributes;
a missing repeat is 0. A hand-built trip without either identity uses `trip:0`.
The Phase-3 cells additionally require an explicit `run_info.episode_id` before
construction. The runner supplies it: mip_nav takes the input `episode` (O109,
MAINTAINING 3.19), the episode row's public id and the run's repeat, and navigate
puts both in `run_info`. Never infer identity from paths, request words, or truth.

VO replays the whole trace with two `numpy.random.SeedSequence(seed)` children:
the first draws scale error and yaw-rate bias, the second draws one yaw-walk
increment per positive-time segment. It matches `NoisyOdometry` exactly at the
same sample times. Real simulator control-step traces sampled more densely have
more random-walk increments; capture-only replay is not a claim of control-step
path identity. Internal coordinates are forward/left, counterclockwise radians;
answers are ahead/right, clockwise degrees. Anchoring changes the relative frame
and uncertainty origin, not the noise stream. A map anchor uses clockwise heading
from picture-up and the supplied scale. Nominal one-sigma errors follow the spec;
map uncertainty combines the anchor's spread and drift by root-sum-of-squares.

MVL sends PNG map and RGB bytes, zlib-compressed raw little-endian float32 depth,
whitelisted calibration fields, the requested k, scale and optional prior to
`POST /v1/locate`. A successful map is cached by its SHA-256; after a failure the
next request sends its bytes again. Returned hypotheses are validated, sorted by
score, and limited to k. Prior fusion belongs to the backend. The caller has a
60-second total deadline, including stalled DNS or a slowly streaming peer; at
most one daemon worker remains in flight, and a late reply cannot mutate cache
state. Errors disclose no transport detail. The brief explicitly requests
`{"places": [], "reason": "localizer unavailable"}` for failures; that takes
precedence over the design JSON's `why` spelling. Valid empty backend responses
use the design's `why` plus `map_size`.

Input schemas are frozen in `schemas.py` from `stage2.phase3_localizers_mcp/1`.
Both Python calls and the actual MCP wire reject malformed inputs, unknown keys,
booleans in numeric fields, and nonfinite numbers. No localizer imports evaluator
or runner code, reads a run folder, or obtains world state. Tests use a local HTTP
stub and real stdio MCP sessions, never a remote backend or paid VLM.
