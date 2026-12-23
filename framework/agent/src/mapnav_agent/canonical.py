"""Canonical JSON and its sha256: the one way the agent core names a declared object by its content.

`canonical_json` sorts keys, uses no spaces, keeps non-ASCII text as it is and refuses NaN and infinities (strict
JSON); `canonical_sha256` is the sha256 of its UTF-8 bytes. The call-order rule set (`rules.Rules.sha256`) and the
skills' bundle, plan and frozen snapshot (`skills`) use it. The toolkit keeps its own hashes of its own records
(robot cards, map parses, runtime records), which the agent core does not replace.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
