"""mapnav_runner: one launcher for every harness in this repository (mip_nav, mapgpt and the reference bounds).

    python -m mapnav_runner COMMAND        (``./mapnav COMMAND``; ``__main__`` lists the commands)

- ``designs``: the harnesses found in ``harnesses/ours/`` and ``harnesses/baselines/``, each asked for its own command contract, and the one builder of
  their commands (per harness it keeps only the evaluation-side readers);
- ``inputs``: the universal inputs, built once per area from this repository; every harness's episode reads them;
- ``robots``: what each robot body tells its method and how a run starts it; the robot cards;
- ``episode``: one episode: a fresh simulator server with the run's body, the start check, the method process, the
  live init gate (setting U) or the given start pose (setting K), the watchdog, the truth dump, scoring, report.json;
- ``machine``: this machine's paths (the Isaac Python, the area stages, the key file, the CLIs), in one profile file;
- ``exits``: the exit statuses of every command.
"""

__version__ = "0.1.0"
