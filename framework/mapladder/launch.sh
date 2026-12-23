#!/usr/bin/env bash
# Prints the task for the agent. Usage: AREA=<area> ./launch.sh > task.txt, then give task.txt to any coding agent with
# write access to this folder. The agent runs the kit's engine (engine/run.py) and adapts it to the area. The area's files must be in inputs/<area>/ (PROMPT.md 1.3) and the Python packages of
# requirements.txt installed (PYTHON names the interpreter, default python3).
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
: "${AREA:?set AREA to the area id, the name of the folder inputs/<area>/}"
PYTHON="${PYTHON:-python3}"
cat <<TASK
You are the map generator of the MapLadder benchmark. Your complete task is the document ${W}/PROMPT.md: read it in full
before doing anything else, then carry out its task inside the working folder ${W} (its first section, for the person
who launches the agent, is not part of your task). The area is: AREA = ${AREA}; its files are in ${W}/inputs/${AREA}/ and are read-only.
The kit's engine draws the maps (PROMPT.md Appendix H); run it from ${W} as:
  OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ${PYTHON} engine/run.py --area ${AREA} --stage world   (later: --stage maps, --stage all)
Judge its world model (PROMPT.md 6.1) and write ${W}/work/${AREA}/adapter.py only where the area needs a choice within the
guidance; never edit the engine except as 3.7 allows. Work in one pass (PROMPT.md 5.3): the maps are drawn once, with no
refinement rounds. Read and write only inside the working folder (scratch files included: nothing under /tmp or
elsewhere), and of the folder read only PROMPT.md, engine/, inputs/${AREA}/, fonts/, templates/ and refs/ (README.md
and docs/ are for people); no network, no git, no model calls.
Do not stop until HANDBACK.md holds your judgement and E3 (PROMPT.md 6.3).
TASK
