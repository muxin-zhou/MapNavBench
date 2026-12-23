"""mapnav_eval: the evaluation side every harness in this repository runs on (START_HERE.md lists them).

Modules
- ``sim``: the simulator server and client (one server process per episode, a Unix socket, eval and oracle tokens), the
  backends (Isaac Sim, the CPU kinematic backend) and robot bodies (the Go2; the point carrier, ``sim.carrier``), the
  shared executor (turn and walk primitives with the stop-only safety layer, stuck and fell), the noisy odometry
  stream, multi-view capture, the run log and the labelled oracle channels (``sim.oracle``, off by default).
- ``run_config``: what a run may receive and how it is run (setting, oracle channels, purpose, split, episode
  isolation, camera, the episode caps the simulator enforces).
- ``score``: THE scorer (the episode record, the success zones, SPL, compliance, localization, pairing); reads truth
  on the evaluation side only.
- ``episode_end``: the episode-end exceptions (``EpisodeEnded``, ``SpawnFailed``) and the failure classifier.
- ``provenance``: what a run runs on (the harness's code identity, the composed stage, the policy) and the out-of-area
  rule's identity.
- ``spawn_precheck``: the spawn pre-check of every start of an episode file (CLI). ``paths``: the paths the harness
  needs (the repository root, and the machine paths from the environment).

The API is versioned (CHANGELOG.md). Nothing here holds method logic.
"""

__version__ = "0.32.0"
