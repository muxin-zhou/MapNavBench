"""The decision-model reply checks the designs share (mapnav_toolkit.decisions): the reported choice distribution
and the token usage."""
import math

import pytest

from mapnav_toolkit.decisions import checked_distribution, reply_usage
from mapnav_toolkit.runtime import ContractError

# A live Jev reply over 37 offered actions: two-decimal values totalling 0.99.
LIVE_ROUNDED_DISTRIBUTION = {
    "candidate_2": 0.0, "candidate_3": 0.0, "candidate_4": 0.0, "candidate_5": 0.01, "candidate_6": 0.0,
    "candidate_7": 0.0, "candidate_8": 0.0, "candidate_9": 0.0, "candidate_10": 0.0, "candidate_11": 0.0,
    "candidate_12": 0.0, "candidate_13": 0.02, "candidate_14": 0.0, "candidate_15": 0.0, "candidate_16": 0.0,
    "candidate_17": 0.01, "candidate_18": 0.23, "candidate_19": 0.15000000000000002, "candidate_20": 0.16,
    "candidate_21": 0.08, "candidate_22": 0.01, "candidate_23": 0.01, "candidate_24": 0.03, "candidate_25": 0.09,
    "candidate_26": 0.0, "candidate_27": 0.0, "candidate_28": 0.0, "candidate_29": 0.0, "candidate_30": 0.01,
    "candidate_31": 0.0, "candidate_32": 0.02, "candidate_33": 0.0, "candidate_34": 0.0, "candidate_35": 0.0,
    "candidate_36": 0.01, "escalate": 0.04, "observe": 0.11}


def test_rounded_live_distribution_is_accepted_normalized_and_its_total_kept():
    normalized, total = checked_distribution(LIVE_ROUNDED_DISTRIBUTION, set(LIVE_ROUNDED_DISTRIBUTION))
    assert total == pytest.approx(0.99)
    assert math.isclose(math.fsum(normalized.values()), 1.0)
    assert max(normalized, key=normalized.get) == "candidate_18"
    offered = ("observe", "escalate", "candidate_2")
    normalized, total = checked_distribution({"observe": 0.33, "escalate": 0.33, "candidate_2": 0.33}, offered)
    assert total == pytest.approx(0.99) and normalized == pytest.approx({key: 1 / 3 for key in offered})


@pytest.mark.parametrize("probabilities", [
    {"observe": 0.33, "escalate": 0.33, "candidate_2": 0.31},  # 0.97: three half-steps allow only 0.015
    {"observe": 0.5, "escalate": 0.5, "candidate_2": 0.5},
    {"observe": 0.0, "escalate": 0.0, "candidate_2": 0.0},
    {"observe": 1.0, "escalate": -0.01, "candidate_2": 0.01},
    {"observe": 0.5, "escalate": 0.5},
    {"observe": 0.5, "escalate": 0.25, "candidate_2": 0.25, "outside": 0.0},
], ids=["total_0.97", "total_1.5", "all_zero", "negative_value", "missing_candidate", "extra_candidate"])
def test_deviations_rounding_cannot_explain_still_fail(probabilities):
    with pytest.raises(ContractError):
        checked_distribution(probabilities, {"observe", "escalate", "candidate_2"})



def test_reply_usage_reports_tokens_and_no_cost():
    assert reply_usage({"usage": {"input_tokens": 120, "output_tokens": 7}}) == {
        "input_tokens": 120, "output_tokens": 7, "total_tokens": 127, "cost_usd": None}
    assert reply_usage({}) == {"input_tokens": None, "output_tokens": None, "total_tokens": None, "cost_usd": None}
    assert reply_usage({"usage": {"input_tokens": 120}})["total_tokens"] is None


@pytest.mark.parametrize("usage", [[1, 2], {"input_tokens": -1}, {"output_tokens": True}, {"input_tokens": 1.5}],
                         ids=["not_an_object", "negative", "boolean", "fractional"])
def test_reply_usage_refuses_what_is_not_a_token_count(usage):
    with pytest.raises(ContractError):
        reply_usage({"usage": usage})
