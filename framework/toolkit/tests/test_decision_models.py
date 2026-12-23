"""The decision-model library (``mapnav_toolkit.decisions.DECISION_MODELS``): each model runs at its family's
provider, and the library holds the four models the owner named (2026-10-21: "for decision model lib add jev 1.14 and
d1 ultra from liquid ai as well")."""
from mapnav_toolkit.decisions import DECISION_MODELS, PROVIDERS, provider_of


def test_the_library_holds_the_jev_and_d1_models():
    assert {"jev-1.13.0", "jev-1.14.0", "d1", "d1-ultra"} <= set(DECISION_MODELS)


def test_each_model_runs_at_its_family_s_provider():
    for model_id, model in DECISION_MODELS.items():
        assert model.id == model_id and model.provider in PROVIDERS
        assert provider_of(model_id) == model.provider, model_id


def test_each_entry_says_what_is_known_of_it():
    assert all(model.note.strip() for model in DECISION_MODELS.values())


def test_liquid_is_reached_as_its_documentation_says():
    """Liquid AI's console documentation ("Getting started", 2026-10-21): System One at
    https://api.liquid.ai/decisions/v1/systemone, the key as a bearer token from LIQUID_API_KEY."""
    liquid = PROVIDERS["liquid"]
    assert liquid.endpoint == "https://api.liquid.ai/decisions/v1/systemone" and liquid.key_env == "LIQUID_API_KEY"
