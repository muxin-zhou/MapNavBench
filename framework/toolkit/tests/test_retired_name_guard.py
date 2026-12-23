"""The refusal of the retired package names (``mapnav_toolkit.retired_names``): once installed, importing a retired
name or a module under it raises ImportError naming where its code went, even when the environment holds a copy of
that name (here a stand-in on PYTHONPATH, as an editable install of another checkout would be). Every suite's
bootstrap (``checkout_first``) installs it (every harness's command too: the agent core's tests). Each case starts a
fresh interpreter."""
import json
import os
from pathlib import Path
import subprocess
import sys

from mapnav_toolkit.retired_names import RETIRED, refusal

TOOLKIT_SRC = Path(__file__).resolve().parents[1] / "src"
OLD = next(iter(RETIRED))
MESSAGE = f"{OLD} is retired: the evaluation package is mapnav_eval"

TRY = f"""
import importlib, json
out = {{}}
for name in ({OLD!r}, {OLD + '.sim.client'!r}):
    try:
        importlib.import_module(name)
        out[name] = "imported"
    except ImportError as exc:
        out[name] = str(exc)
print(json.dumps(out))
"""


def stand_in(tmp_path) -> Path:
    """A folder holding a copy of the retired package (with a submodule), as an old install would provide it."""
    folder = tmp_path / "environment"
    (folder / OLD / "sim").mkdir(parents=True)
    (folder / OLD / "__init__.py").write_text("STAND_IN = True\n")
    (folder / OLD / "sim" / "__init__.py").write_text("")
    (folder / OLD / "sim" / "client.py").write_text("")
    return folder


def run(code: str, tmp_path) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env |= {"PYTHONPATH": os.pathsep.join([str(stand_in(tmp_path)), str(TOOLKIT_SRC)]), "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-B", "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_the_message_names_the_successor():
    assert refusal(OLD) == refusal(OLD + ".sim.client") == MESSAGE


def test_without_it_the_old_copy_loads(tmp_path):
    """The control: in this environment a plain import gets the stand-in, so the cases below can tell."""
    assert run(TRY, tmp_path) == {OLD: "imported", OLD + ".sim.client": "imported"}


def test_installed_it_refuses_the_name_and_every_module_under_it(tmp_path):
    code = "from mapnav_toolkit.retired_names import install\ninstall()\ninstall()\n" + TRY
    assert run(code, tmp_path) == {OLD: MESSAGE, OLD + ".sim.client": MESSAGE}


def test_a_retired_module_already_imported_is_refused(tmp_path):
    code = (f"import json, {OLD}\nfrom mapnav_toolkit.retired_names import install\n"
            "try:\n    install()\n    print(json.dumps('installed'))\n"
            "except ImportError as exc:\n    print(json.dumps(str(exc)))\n")
    assert run(code, tmp_path) == f"{MESSAGE} (already imported: {OLD})"


def test_every_suite_bootstrap_installs_it(tmp_path):
    (tmp_path / "src").mkdir()
    code = (f"from mapnav_toolkit.testing.checkout import checkout_first\n"
            f"checkout_first({str(tmp_path)!r}, ['src'])\n" + TRY)
    assert run(code, tmp_path) == {OLD: MESSAGE, OLD + ".sim.client": MESSAGE}
