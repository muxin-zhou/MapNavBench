"""The blocked check's request shape, records, accounting, provider and credential handling (offline)."""
import io
import json

import pytest

from mapnav_toolkit import controller as controller_module
import mapnav_toolkit.decisions as decisions
from mapnav_toolkit.blocked_check import CHOICES, BlockedCheck, BlockedCheckError
from mapnav_toolkit.controller import WalkLimits
from mapnav_toolkit.decisions import PROVIDERS
from mapnav_toolkit.runtime import BudgetLimits, ContractError, Ledger
from mapnav_toolkit.testing.fake_world import FAKE_GEOMETRY, FakeSim

TYPESAFE_KEY_ENV = PROVIDERS["typesafe"].key_env         # the default model's provider's key variable
DEFAULT = {"model": "jev-1", "backend": "typesafe"}  # the blocked_check role, resolved

STATE = {"target_bearing_deg": 0.0, "step_m": 2.0, "corridors": [], "detections": [],
         "go_arounds_used": 0, "go_arounds_left": 3}
SECRET = "sk-test-secret-0123456789"


def good(body):
    criteria = body["questions"]["action"]["criteria"]
    return {"model": "jev-1", "usage": {"input_tokens": 10, "output_tokens": 2},
            "answers": {"action": {"type": "choice", "choice": "blocked", "confidence": 0.7,
                                   "probabilities": {key: 1 / len(criteria) for key in criteria}}}}


def test_request_has_the_vendored_choice_shape_and_is_recorded(tmp_path):
    bodies = []
    check = BlockedCheck("jev-1", transport=lambda body: bodies.append(body) or good(body),
                         record_dir=tmp_path)
    result = check.check(STATE)
    body = bodies[0]
    assert set(body) == {"model", "state", "questions"} and body["model"] == "jev-1"
    question = body["questions"]["action"]
    assert question["type"] == "choice" and set(question["criteria"]) == set(CHOICES)
    assert all(isinstance(row["meaning"], str) for row in question["criteria"].values())
    assert result["choice"] == "blocked" and result["confidence"] == 0.7
    assert result["probabilities"]["continue"] == pytest.approx(0.25)
    assert len(list(tmp_path.glob("*.request.json"))) == 1
    record = json.loads(open(result["record_path"]).read())
    assert record["choice"] == "blocked" and record["backend"] == "typesafe_http_choice"
    for path in tmp_path.glob("*.json"):                       # the records: sorted keys, UTF-8 text
        text = path.read_text(encoding="utf-8")
        assert text == json.dumps(json.loads(text), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def test_offered_subset_and_unknown_choice():
    check = BlockedCheck("jev-1", transport=good)
    assert check.check(STATE, {"blocked": CHOICES["blocked"]})["choice"] == "blocked"
    with pytest.raises(ContractError):
        check.check(STATE, {"jump": "no"})


@pytest.mark.parametrize("bad", [
    None, [], {"answers": {}}, {"model": "jev-1", "answers": {"action": {"type": "choice", "choice": "blocked"}}},
    {"model": "jev-1", "answers": {"action": {"type": "choice", "choice": "blocked", "confidence": 2,
                                              "probabilities": {k: 0.25 for k in CHOICES}}}}])
def test_unusable_reply_is_one_charged_recorded_call(tmp_path, bad):
    calls = []
    ledger = Ledger()
    check = BlockedCheck("jev-1", transport=lambda body: calls.append(1) or bad, record_dir=tmp_path,
                         ledger=ledger)
    with pytest.raises(BlockedCheckError) as caught:
        check.check(STATE)
    assert len(calls) == 1 and caught.value.record_path is not None
    stage = ledger.summary()["model_usage_by_stage"]["jev-blocked"]
    assert stage["calls"] == 1 and stage["failures"] == 1


def test_credential_only_from_env_and_never_recorded(tmp_path, monkeypatch):
    check = BlockedCheck("jev-1", record_dir=tmp_path)
    monkeypatch.delenv(TYPESAFE_KEY_ENV, raising=False)
    with pytest.raises(ContractError):
        check.preflight()
    with pytest.raises(ContractError):
        check.check(STATE)
    assert not list(tmp_path.iterdir())                      # refused before any record or charge
    monkeypatch.setenv(TYPESAFE_KEY_ENV, SECRET)
    seen = []

    def echoing_http(body, headers):
        seen.append(headers["Authorization"])
        return good(body) | {"echo": headers["Authorization"]}
    monkeypatch.setattr(check.client, "post", echoing_http)
    check.check(STATE)

    def failing_http(body, headers):
        raise RuntimeError(f"connection refused for {headers['Authorization']}")
    monkeypatch.setattr(check.client, "post", failing_http)
    with pytest.raises(BlockedCheckError) as caught:
        check.check(STATE)
    assert seen == [f"Bearer {SECRET}"] and SECRET not in str(caught.value)
    stored = "".join(path.read_text() for path in tmp_path.iterdir())
    assert SECRET not in stored and "[redacted]" in stored


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.parametrize("model,provider,expected", [("jev-1.13.0", None, "typesafe"), ("d1", None, "liquid"),
                                                     ("d1-ultra", None, "liquid"), ("own-model", "liquid", "liquid"),
                                                     ("own-model", "typesafe", "typesafe")])
def test_the_check_posts_to_its_model_s_provider_with_that_provider_s_key(tmp_path, monkeypatch, model, provider,
                                                                         expected):
    """The provider is the one the model's id names, or the one given; the request goes to that provider's endpoint
    with that provider's key (each provider's key differs here), and the record names it."""
    for name, entry in PROVIDERS.items():
        monkeypatch.setenv(entry.key_env, f"{SECRET}-{name}")
    seen = []

    def fake_urlopen(request, timeout):
        seen.append((request.full_url, request.get_header("Authorization")))
        return Response(json.dumps(good(json.loads(request.data))).encode())
    monkeypatch.setattr(decisions, "urlopen", fake_urlopen)
    check = BlockedCheck(model, provider=provider, record_dir=tmp_path)
    check.preflight()
    record = json.loads(open(check.check(STATE)["record_path"]).read())
    assert seen == [(PROVIDERS[expected].endpoint, f"Bearer {SECRET}-{expected}")]
    assert record["backend"] == f"{expected}_http_choice" and record["requested_model"] == model
    stored = "".join(path.read_text() for path in tmp_path.iterdir())
    assert SECRET not in stored


def test_every_library_model_gets_the_same_request_as_jev_but_its_own_model_id(tmp_path, monkeypatch):
    """One interface for every provider (owner, 2026-10-21: d1 "should able to share same interface with jev"): the
    blocked check's request body for each model of the library is Jev 1.13's with only ``model`` changed."""
    from mapnav_toolkit.decisions import DECISION_MODELS
    for name, entry in PROVIDERS.items():
        monkeypatch.setenv(entry.key_env, f"{SECRET}-{name}")
    bodies = {}

    def fake_urlopen(request, timeout):
        body = json.loads(request.data)
        bodies[body.get("model")] = body
        return Response(json.dumps(good(body)).encode())
    monkeypatch.setattr(decisions, "urlopen", fake_urlopen)
    for model in DECISION_MODELS:
        check = BlockedCheck(model, record_dir=tmp_path / model)
        check.preflight()
        check.check(STATE)
    assert set(bodies) == set(DECISION_MODELS)
    reference = dict(bodies["jev-1.13.0"], model=None)
    assert all(dict(body, model=None) == reference for body in bodies.values())


def test_a_model_of_no_family_needs_its_provider_and_an_unknown_provider_is_refused(monkeypatch):
    with pytest.raises(ContractError, match="names no provider"):
        BlockedCheck("own-model", transport=good)
    with pytest.raises(ContractError, match="unknown decision-model provider 'nowhere'"):
        BlockedCheck("jev-1", provider="nowhere", transport=good)


def test_preflight_needs_the_key_of_the_model_s_own_provider(monkeypatch):
    """Another provider's key does not do: a Liquid model needs LIQUID_API_KEY, whatever else is set."""
    monkeypatch.setenv(PROVIDERS["typesafe"].key_env, SECRET)
    monkeypatch.delenv(PROVIDERS["liquid"].key_env, raising=False)
    BlockedCheck("jev-1").preflight()
    with pytest.raises(ContractError, match=PROVIDERS["liquid"].key_env):
        BlockedCheck("d1-ultra").preflight()


@pytest.mark.parametrize("model, options, words", [
    (" ", {}, "select an explicit decision model"),
    ("jev-1", {"timeout_s": 0}, "the blocked check's timeout must be positive"),
    ("jev-1", {"timeout_s": float("nan")}, "the blocked check's timeout"),
])
def test_a_check_it_cannot_run_is_refused_at_setup(model, options, words):
    with pytest.raises(ContractError, match=words):
        BlockedCheck(model, transport=good, **options)


def test_a_cost_threshold_on_the_ledger_never_stops_an_unpriced_check():
    """A decision model reports tokens, not cost: under a ledger with a USD threshold every check is charged and runs,
    each counted as a call without cost, and the threshold is never reached by them."""
    ledger = Ledger(BudgetLimits(max_cost_usd=0.01))
    check = BlockedCheck("jev-1", transport=good, ledger=ledger)
    for _ in range(3):
        assert check.check(STATE)["choice"]
    summary = ledger.summary()
    assert summary["counts"]["model_calls"] == 3 and summary["calls_without_cost"] == 3
    assert summary["cost_usd"] is None and summary["known_cost_usd"] == 0.0
    ledger.check()


def test_connect_builds_the_depth_adapter_from_the_driver_config(tmp_path, monkeypatch):
    import mapnav_toolkit.perception as perception
    received = {}

    def fake_connect(*, ledger, **options):
        received.update(options)
        robot = perception.RobotGeometry(**options["geometry"])
        return perception.DepthHarnessAdapter(FakeSim(), ledger, geometry=robot, own_client=True)
    monkeypatch.setattr(perception, "connect_depth_harness", fake_connect)
    monkeypatch.setenv(TYPESAFE_KEY_ENV, SECRET)
    capability = {"max_step_up_m": 0.2, "max_step_down_m": 0.2, "body_length_m": 0.7, "body_width_m": 0.4,
                  "semantic_blocking": {"water": []}, "source": "test", "step_crossing": "continuous"}
    config = {"socket_path": "/tmp/none.sock", "geometry": FAKE_GEOMETRY | {"foot_length_m": 0.06},
              "capability": capability}
    point = controller_module.connect(config, ledger=Ledger(), blocked_check=DEFAULT, limits=WalkLimits(),
                                      records_dir=tmp_path)
    assert type(received["capability"]).__name__ == "RobotCapability" and received["socket_path"] == config["socket_path"]
    observation = point.capture()
    assert point.adapter.depth_frame(observation.id, "front_b000") is not None
    assert point.jev.record_dir == tmp_path / "jev_calls"
    assert (point.jev.model, point.jev.provider) == ("jev-1", PROVIDERS["typesafe"])
    monkeypatch.delenv(TYPESAFE_KEY_ENV)
    with pytest.raises(ContractError):
        controller_module.connect(config, ledger=Ledger(), blocked_check=DEFAULT, limits=WalkLimits(),
                                  records_dir=tmp_path)


def test_connect_without_a_depth_tap_refuses_a_missing_key_before_the_harness(tmp_path, monkeypatch):
    import mapnav_toolkit.perception as perception
    adapters = []

    def fake_connect(*, ledger, **options):
        robot = perception.RobotGeometry(**options["geometry"])
        adapters.append(perception.DepthHarnessAdapter(FakeSim(), ledger, geometry=robot, own_client=True))
        return adapters[-1]
    monkeypatch.setattr(perception, "connect_depth_harness", fake_connect)
    monkeypatch.setenv(TYPESAFE_KEY_ENV, SECRET)
    config = {"socket_path": "/tmp/none.sock", "geometry": FAKE_GEOMETRY}
    point = controller_module.connect(config, ledger=Ledger(), blocked_check=DEFAULT,
                                      limits=WalkLimits(step_m=1.0), records_dir=tmp_path, depth_tap=False)
    assert point.adapter is adapters[0]                         # the adapter itself, no depth tap
    assert point.limits == WalkLimits(step_m=1.0)
    monkeypatch.delenv(TYPESAFE_KEY_ENV)
    with pytest.raises(ContractError, match=TYPESAFE_KEY_ENV):
        controller_module.connect(config, ledger=Ledger(), blocked_check=DEFAULT, limits=WalkLimits(),
                                  records_dir=tmp_path, depth_tap=False)
    assert len(adapters) == 1                                  # refused before the harness is connected
    # the role's provider reaches the check: a model of no family at Liquid needs Liquid's key, TypeSafe's will not do
    monkeypatch.setenv(TYPESAFE_KEY_ENV, SECRET)
    monkeypatch.delenv(PROVIDERS["liquid"].key_env, raising=False)
    with pytest.raises(ContractError, match=PROVIDERS["liquid"].key_env):
        controller_module.connect(config, ledger=Ledger(), blocked_check={"model": "own", "backend": "liquid"},
                                  limits=WalkLimits(), records_dir=tmp_path, depth_tap=False)
    monkeypatch.setenv(PROVIDERS["liquid"].key_env, SECRET)
    point = controller_module.connect(config, ledger=Ledger(), blocked_check={"model": "own", "backend": "liquid"},
                                      limits=WalkLimits(), records_dir=tmp_path, depth_tap=False)
    assert (point.jev.model, point.jev.provider) == ("own", PROVIDERS["liquid"]) and len(adapters) == 2


def test_connect_with_a_check_that_calls_no_model_needs_no_key(tmp_path, monkeypatch):
    """The reference bounds' controller: a rule check instead of the blocked check's model; no provider key is read,
    no record folder is made; giving both, or neither, is refused before the harness is connected."""
    import mapnav_toolkit.perception as perception
    from mapnav_toolkit.blocked_check import RuleBlockedCheck
    adapters = []

    def fake_connect(*, ledger, **options):
        robot = perception.RobotGeometry(**options["geometry"])
        adapters.append(perception.DepthHarnessAdapter(FakeSim(), ledger, geometry=robot, own_client=True))
        return adapters[-1]
    monkeypatch.setattr(perception, "connect_depth_harness", fake_connect)
    for provider in PROVIDERS.values():
        monkeypatch.delenv(provider.key_env, raising=False)
    config = {"socket_path": "/tmp/none.sock", "geometry": FAKE_GEOMETRY}
    rule = RuleBlockedCheck()
    point = controller_module.connect(config, ledger=Ledger(), checker=rule, limits=WalkLimits(),
                                      records_dir=tmp_path)
    assert point.jev is rule and not (tmp_path / "jev_calls").exists() and len(adapters) == 1
    for kwargs in ({}, {"checker": rule, "blocked_check": DEFAULT}):
        with pytest.raises(ContractError, match="not both"):
            controller_module.connect(config, ledger=Ledger(), limits=WalkLimits(), records_dir=tmp_path, **kwargs)
    assert len(adapters) == 1


def test_connect_takes_the_bodys_look_ahead_and_keeps_it_from_the_harness_connection(tmp_path, monkeypatch):
    import mapnav_toolkit.perception as perception
    from mapnav_toolkit.blocked_check import RuleBlockedCheck
    received = {}

    def fake_connect(*, ledger, **options):
        received.clear()
        received.update(options)
        robot = perception.RobotGeometry(**options["geometry"])
        return perception.DepthHarnessAdapter(FakeSim(), ledger, geometry=robot, own_client=True)
    monkeypatch.setattr(perception, "connect_depth_harness", fake_connect)
    config = {"socket_path": "/tmp/none.sock", "geometry": FAKE_GEOMETRY}

    def connected(**more):
        return controller_module.connect(config | more, ledger=Ledger(), checker=RuleBlockedCheck(),
                                         limits=WalkLimits(),
                                         records_dir=tmp_path)
    assert connected().look_ahead is True and "look_ahead" not in received
    assert connected(look_ahead=False).look_ahead is False and "look_ahead" not in received
    with pytest.raises(ContractError, match="look_ahead must be true or false"):
        connected(look_ahead="no")

def test_the_controller_walk_limits_have_their_own_defaults():
    assert WalkLimits() == WalkLimits(step_m=2.0, max_leg_cap_m=60.0, approach_cap_m=20.0, max_go_arounds_per_leg=3,
                                      max_jev_calls=600)
