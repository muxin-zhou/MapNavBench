"""The runner's exit statuses agree with the harness's, and ``say_refused`` prints one line and returns the status it
is given. The runner defines EXIT_REFUSED itself: the bootstrap refuses through ``exits`` before it knows which
harness is imported, so ``exits`` cannot take the number from the harness."""
from mapnav_eval import exits as harness_exits
from mapnav_eval.sim import gpu

from mapnav_runner import exits


def test_the_runner_and_the_harness_refuse_with_the_same_statuses():
    assert exits.EXIT_REFUSED == harness_exits.EXIT_REFUSED == 2
    assert exits.EXIT_BUSY == gpu.EXIT_BUSY == 75


def test_say_refused_prints_one_line_and_returns_its_status(capsys):
    assert exits.say_refused("no inputs") == exits.EXIT_REFUSED
    assert exits.say_refused("the GPU is held", exits.EXIT_BUSY) == exits.EXIT_BUSY
    assert capsys.readouterr().err == "refused: no inputs\nrefused: the GPU is held\n"
