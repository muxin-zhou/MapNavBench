"""What a model reads, rendered by MIP's own code (its runner's compose, its ToolSet) from the prompts group and the tool modules, as JSON: run in
MIP's interpreter by golden_words.py, with the overrides the trip would give. It prints {"system", "first_message", "tools"}."""
import json
import sys
from pathlib import Path

MIP_CODE = Path(__file__).resolve().parents[1] / "src" / "mip_nav" / "mip_code"
sys.path.insert(0, str(MIP_CODE))

from hydra.utils import instantiate  # noqa: E402

import runner  # noqa: E402

app = runner.compose_app(sys.argv[1], sys.argv[3:])
tool_set = instantiate(app["agent"]["tools"], _convert_="all")
told = tool_set.episode_prompts({"task": sys.argv[2]}, app["task"]["step_budget"])
print(json.dumps({"system": told.briefing, "first_message": told.first_prompt, "tools": tool_set.descriptions("nav")}, indent=1, sort_keys=True))
