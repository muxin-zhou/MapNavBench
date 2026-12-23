# Tools

Generated from `mapnav_agent.tools.REGISTRY`; from the repository root: `PYTHONPATH=framework/toolkit/src:framework/agent/src python -B -m mapnav_agent.tools > framework/agent/TOOLS.md`. `tests/test_tools.py` keeps this file equal to it: edit the registry, never this file. Each tool's JSON Schema is the contract every model call's `tools.json` records for the tools its role is offered (`tools_offered`); `python -B -m mapnav_agent.tools --json-schema` prints them all.

Effects: a tool of any effect is served by `mapnav_agent.actions.ToolCalls`, which writes its `tool_call` row (with the effect) and `tool_result` row, applies the harness's call-order rules (`mapnav_agent.rules`; a refusal is a `gate` result the model reads) and ends the trip after an `end_trip` tool. The action tools' handler is `mapnav_agent.actions.ActionTools`.

| Tool | Effect | Handler method | What it returns | Refusal text starts |
|---|---|---|---|---|
| `walk` | move | `walk` | a leg by the point controller: it turns to the bearing or the pixel's direction, then walks up to cap_m metres, checking every step for obstacles; returns how far it walked and how the leg ended | `walk error: ` |
| `turn` | move | `turn` | a turn in place by the point controller; returns the degrees turned by odometry | `turn error: ` |
| `look` | read | `look` | a capture of the rig's views now (the cameras the harness gives the role), as pictures with their view ids and directions; the robot does not move | `look error: ` |
| `declare_arrival` | end_trip | `declare_arrival` | ends the trip with a declared arrival (the one arrival_declared event, with the evidence and node) | `declare_arrival error: ` |
| `note` | read | `note` | a progress note the model keeps for itself (recorded in the tool_call row); returns the count kept | `note error: ` |
| `observe` | read | `observe` | a look without moving: target "world" returns the rig's views now (a look; each picture after its direction label), target "map" the map the trip gives (refused, no_map, when the run withholds it) | `observe error: ` |
| `step` | move | `step` | a list of actions run in order through the action tools: walk straight ahead up to m metres (a walk at bearing 0 with cap m), turn d degrees clockwise, declare arrival (ends the trip); it halts early when a walk is blocked or the trip ends, and returns what each action that ran did | `step error: ` |
| `open_door` | move | `open_door` | open the closed door in front of the robot; the robot must face the door and be close to it | `open_door: ` |
| `map` | read | `map` | the agent's own map of the map's reading (mapnav_toolkit.working_graph): a list of statements, each accepted or refused on its own, and at most one question (here, way_to), answered in the core's words; it moves nothing | `map error: ` |
| `go_to` | move | `go_to` | an approach by the point controller toward a pixel of a view of the last look: refused before any motion when the robot moved or turned since that look, the view is not one of its views, or the depth at the pixel has no return; else it turns to the pixel's direction and walks until the controller's stop distance short of the point by that measured range, at most cap_m metres; returns the range measured, how far it walked, how far the point is where it stopped (by odometry) and how it ended | `` |
| `odometry` | read | `odometry` | the robot's pose by its own odometry measured from the trip's start (metres ahead or behind and right or left of the way it first faced, and its facing), in the odometry line's words; it moves nothing and takes no argument | `odometry error: ` |
| `ask_where` | read | `ask_where` | the true pose on the map now, as the oracle level tells it (a labelled oracle row's, read through its relay), then the questions left; a question past the run's count reads nothing; it moves nothing and takes no argument | `ask_where error: ` |

## `walk`

| Argument | Type | Required | Bounds |
|---|---|---|---|
| `bearing_deg` | number \| null | unless view_id and pixel are given | [-180, 180], clockwise from ahead |
| `view_id` | string \| null | with pixel, instead of bearing_deg | a view of the last look |
| `pixel` | list[number] \| null | with view_id | [u, v] inside that view |
| `cap_m` | number | yes | > 0 metres; at most the harness's max_cap_m |
| `reason` | string | no | why the tool could change the decision |

JSON Schema (`ToolSpec.json_schema`; `spec_sha256` 6d808204912bb830ce2917dc47b2307359996df8914a077c420ef543bd3aea36):

```json
{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "title": "walk",
 "description": "a leg by the point controller: it turns to the bearing or the pixel's direction, then walks up to cap_m metres, checking every step for obstacles; returns how far it walked and how the leg ended",
 "type": "object",
 "properties": {
  "tool": {
   "const": "walk"
  },
  "bearing_deg": {
   "type": [
    "number",
    "null"
   ],
   "minimum": -180,
   "maximum": 180,
   "description": "[-180, 180], clockwise from ahead",
   "x-required-when": "unless view_id and pixel are given"
  },
  "view_id": {
   "type": [
    "string",
    "null"
   ],
   "minLength": 1,
   "description": "a view of the last look",
   "x-required-when": "with pixel, instead of bearing_deg"
  },
  "pixel": {
   "anyOf": [
    {
     "type": "array",
     "items": {
      "type": "number"
     }
    },
    {
     "type": "null"
    }
   ],
   "minItems": 2,
   "maxItems": 2,
   "items": {
    "type": "number",
    "minimum": 0
   },
   "description": "[u, v] inside that view",
   "x-required-when": "with view_id"
  },
  "cap_m": {
   "type": "number",
   "exclusiveMinimum": 0,
   "description": "> 0 metres; at most the harness's max_cap_m"
  },
  "reason": {
   "type": "string",
   "description": "why the tool could change the decision"
  }
 },
 "required": [
  "tool",
  "cap_m"
 ],
 "x-effect": "move"
}
```

## `turn`

| Argument | Type | Required | Bounds |
|---|---|---|---|
| `degrees` | number | yes | 0 < \|degrees\| <= 180, clockwise (negative: counter-clockwise) |
| `reason` | string | no | why the tool could change the decision |

JSON Schema (`ToolSpec.json_schema`; `spec_sha256` ef8d19c0909038f217f57116d4ad1ed7c3ce43df3a009857376cee76cfbfaef1):

```json
{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "title": "turn",
 "description": "a turn in place by the point controller; returns the degrees turned by odometry",
 "type": "object",
 "properties": {
  "tool": {
   "const": "turn"
  },
  "degrees": {
   "type": "number",
   "minimum": -180,
   "maximum": 180,
   "not": {
    "const": 0
   },
   "description": "0 < |degrees| <= 180, clockwise (negative: counter-clockwise)"
  },
  "reason": {
   "type": "string",
   "description": "why the tool could change the decision"
  }
 },
 "required": [
  "tool",
  "degrees"
 ],
 "x-effect": "move"
}
```

## `look`

| Argument | Type | Required | Bounds |
|---|---|---|---|
| `reason` | string | no | why the tool could change the decision |

JSON Schema (`ToolSpec.json_schema`; `spec_sha256` 4f72d7f9d151dd168d5d85101279e963dce826f7622f4d2825dbb2688e244545):

```json
{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "title": "look",
 "description": "a capture of the rig's views now (the cameras the harness gives the role), as pictures with their view ids and directions; the robot does not move",
 "type": "object",
 "properties": {
  "tool": {
   "const": "look"
  },
  "reason": {
   "type": "string",
   "description": "why the tool could change the decision"
  }
 },
 "required": [
  "tool"
 ],
 "x-effect": "read"
}
```

## `declare_arrival`

| Argument | Type | Required | Bounds |
|---|---|---|---|
| `evidence` | string | yes | what shows the robot is at the goal |
| `node` | string \| null | no | the map node the model believes it is at |
| `reason` | string | no | why the tool could change the decision |

JSON Schema (`ToolSpec.json_schema`; `spec_sha256` ddc213364a94157f0d6a29645ea3ac34d244ca76094002c535100992d6c82bfe):

```json
{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "title": "declare_arrival",
 "description": "ends the trip with a declared arrival (the one arrival_declared event, with the evidence and node)",
 "type": "object",
 "properties": {
  "tool": {
   "const": "declare_arrival"
  },
  "evidence": {
   "type": "string",
   "pattern": "\\S",
   "description": "what shows the robot is at the goal"
  },
  "node": {
   "type": [
    "string",
    "null"
   ],
   "description": "the map node the model believes it is at"
  },
  "reason": {
   "type": "string",
   "description": "why the tool could change the decision"
  }
 },
 "required": [
  "tool",
  "evidence"
 ],
 "x-effect": "end_trip"
}
```

## `note`

| Argument | Type | Required | Bounds |
|---|---|---|---|
| `text` | string | yes | 1 to 1000 characters |
| `reason` | string | no | why the tool could change the decision |

JSON Schema (`ToolSpec.json_schema`; `spec_sha256` ffbf8a023e4262385e4b83d060e8c73a9ac655e39d70b8dd950dd9941d494dba):

```json
{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "title": "note",
 "description": "a progress note the model keeps for itself (recorded in the tool_call row); returns the count kept",
 "type": "object",
 "properties": {
  "tool": {
   "const": "note"
  },
  "text": {
   "type": "string",
   "pattern": "\\S",
   "maxLength": 1000,
   "description": "1 to 1000 characters"
  },
  "reason": {
   "type": "string",
   "description": "why the tool could change the decision"
  }
 },
 "required": [
  "tool",
  "text"
 ],
 "x-effect": "read"
}
```

## `observe`

| Argument | Type | Required | Bounds |
|---|---|---|---|
| `target` | string | yes | "world" or "map" |

JSON Schema (`ToolSpec.json_schema`; `spec_sha256` ba7de46ad943bf662cec59c6800c5315736c8f3ec7d22f3dc7d5b167d40364aa):

```json
{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "title": "observe",
 "description": "a look without moving: target \"world\" returns the rig's views now (a look; each picture after its direction label), target \"map\" the map the trip gives (refused, no_map, when the run withholds it)",
 "type": "object",
 "properties": {
  "tool": {
   "const": "observe"
  },
  "target": {
   "type": "string",
   "enum": [
    "world",
    "map"
   ],
   "description": "\"world\" or \"map\""
  }
 },
 "required": [
  "tool",
  "target"
 ],
 "x-effect": "read"
}
```

## `step`

| Argument | Type | Required | Bounds |
|---|---|---|---|
| `actions` | list[object] | yes | 1 to the harness's max_actions actions in order, each {"walk": m} (0 < m <= the harness's longest walk), {"turn": d} (0 < \|d\| <= 180, clockwise) or {"declare_arrival": "<evidence>"} |

JSON Schema (`ToolSpec.json_schema`; `spec_sha256` 71e687ee0c019eb8b0042e39d8cd6a599406681d3d11d55463896f992359007a):

```json
{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "title": "step",
 "description": "a list of actions run in order through the action tools: walk straight ahead up to m metres (a walk at bearing 0 with cap m), turn d degrees clockwise, declare arrival (ends the trip); it halts early when a walk is blocked or the trip ends, and returns what each action that ran did",
 "type": "object",
 "properties": {
  "tool": {
   "const": "step"
  },
  "actions": {
   "type": "array",
   "items": {
    "type": "object",
    "oneOf": [
     {
      "type": "object",
      "properties": {
       "walk": {
        "type": "number",
        "exclusiveMinimum": 0
       }
      },
      "required": [
       "walk"
      ],
      "additionalProperties": false
     },
     {
      "type": "object",
      "properties": {
       "turn": {
        "type": "number",
        "minimum": -180,
        "maximum": 180,
        "not": {
         "const": 0
        }
       }
      },
      "required": [
       "turn"
      ],
      "additionalProperties": false
     },
     {
      "type": "object",
      "properties": {
       "declare_arrival": {
        "type": "string",
        "pattern": "\\S"
       }
      },
      "required": [
       "declare_arrival"
      ],
      "additionalProperties": false
     }
    ]
   },
   "minItems": 1,
   "description": "1 to the harness's max_actions actions in order, each {\"walk\": m} (0 < m <= the harness's longest walk), {\"turn\": d} (0 < |d| <= 180, clockwise) or {\"declare_arrival\": \"<evidence>\"}"
  }
 },
 "required": [
  "tool",
  "actions"
 ],
 "x-effect": "move"
}
```

## `open_door`

| Argument | Type | Required | Bounds |
|---|---|---|---|
| `reason` | string | no | why the tool could change the decision |

JSON Schema (`ToolSpec.json_schema`; `spec_sha256` be686925653dcae5da4fe932be0e6edce13dfeb7d2610642702be4d55d4879a8):

```json
{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "title": "open_door",
 "description": "open the closed door in front of the robot; the robot must face the door and be close to it",
 "type": "object",
 "properties": {
  "tool": {
   "const": "open_door"
  },
  "reason": {
   "type": "string",
   "description": "why the tool could change the decision"
  }
 },
 "required": [
  "tool"
 ],
 "x-effect": "move"
}
```

## `map`

| Argument | Type | Required | Bounds |
|---|---|---|---|
| `do` | list[object] \| null | no | at most 16 statements in order, each one word and what it takes ({"at": {...}}, {"add": {...}}, {"move": {...}}, {"set": {...}}, {"judge": {...}}, {"retire": {...}} or {"rule": {...}}) |
| `ask` | object \| null | no | {"here": true} or {"way_to": "<node or place>"} |

JSON Schema (`ToolSpec.json_schema`; `spec_sha256` c573132f5106530bf675ae0974951f3b5669d1d3ee67efac779c89299c65df8f):

```json
{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "title": "map",
 "description": "the agent's own map of the map's reading (mapnav_toolkit.working_graph): a list of statements, each accepted or refused on its own, and at most one question (here, way_to), answered in the core's words; it moves nothing",
 "type": "object",
 "properties": {
  "tool": {
   "const": "map"
  },
  "do": {
   "anyOf": [
    {
     "type": "array",
     "items": {
      "type": "object"
     }
    },
    {
     "type": "null"
    }
   ],
   "description": "at most 16 statements in order, each one word and what it takes ({\"at\": {...}}, {\"add\": {...}}, {\"move\": {...}}, {\"set\": {...}}, {\"judge\": {...}}, {\"retire\": {...}} or {\"rule\": {...}})"
  },
  "ask": {
   "type": [
    "object",
    "null"
   ],
   "description": "{\"here\": true} or {\"way_to\": \"<node or place>\"}"
  }
 },
 "required": [
  "tool"
 ],
 "x-effect": "read"
}
```

## `go_to`

| Argument | Type | Required | Bounds |
|---|---|---|---|
| `view_id` | string | yes | a view of the last look |
| `pixel` | list[number] | yes | [u, v] inside that view, in the frame's own pixels |
| `cap_m` | number | yes | > 0 metres; at most the controller's approach cap |
| `reason` | string | no | why the tool could change the decision |

JSON Schema (`ToolSpec.json_schema`; `spec_sha256` c5ce7de7302d08caf0c254b702b19f7dd013ce81ae1902aee1a2a0c735d702b1):

```json
{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "title": "go_to",
 "description": "an approach by the point controller toward a pixel of a view of the last look: refused before any motion when the robot moved or turned since that look, the view is not one of its views, or the depth at the pixel has no return; else it turns to the pixel's direction and walks until the controller's stop distance short of the point by that measured range, at most cap_m metres; returns the range measured, how far it walked, how far the point is where it stopped (by odometry) and how it ended",
 "type": "object",
 "properties": {
  "tool": {
   "const": "go_to"
  },
  "view_id": {
   "type": "string",
   "minLength": 1,
   "description": "a view of the last look"
  },
  "pixel": {
   "type": "array",
   "items": {
    "type": "number",
    "minimum": 0
   },
   "minItems": 2,
   "maxItems": 2,
   "description": "[u, v] inside that view, in the frame's own pixels"
  },
  "cap_m": {
   "type": "number",
   "exclusiveMinimum": 0,
   "description": "> 0 metres; at most the controller's approach cap"
  },
  "reason": {
   "type": "string",
   "description": "why the tool could change the decision"
  }
 },
 "required": [
  "tool",
  "view_id",
  "pixel",
  "cap_m"
 ],
 "x-effect": "move"
}
```

## `odometry`

| Argument | Type | Required | Bounds |
|---|---|---|---|

JSON Schema (`ToolSpec.json_schema`; `spec_sha256` e5bdaef8cb16e138cae43dfdf876230f8670ec6aa7be7d99c942a0dc6cd40947):

```json
{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "title": "odometry",
 "description": "the robot's pose by its own odometry measured from the trip's start (metres ahead or behind and right or left of the way it first faced, and its facing), in the odometry line's words; it moves nothing and takes no argument",
 "type": "object",
 "properties": {
  "tool": {
   "const": "odometry"
  }
 },
 "required": [
  "tool"
 ],
 "x-effect": "read"
}
```

## `ask_where`

| Argument | Type | Required | Bounds |
|---|---|---|---|

JSON Schema (`ToolSpec.json_schema`; `spec_sha256` 00e7e73c8c52e74224fd2ad3ef65d9c0fd41f0c68965a8826379e15829a77939):

```json
{
 "$schema": "https://json-schema.org/draft/2020-12/schema",
 "title": "ask_where",
 "description": "the true pose on the map now, as the oracle level tells it (a labelled oracle row's, read through its relay), then the questions left; a question past the run's count reads nothing; it moves nothing and takes no argument",
 "type": "object",
 "properties": {
  "tool": {
   "const": "ask_where"
  }
 },
 "required": [
  "tool"
 ],
 "x-effect": "read"
}
```

## Results

Status: `ok`, `refused`, `failed` (an `ok` result's code is null).

| Code | Meaning |
|---|---|
| `unknown_view` | walk: the view is not in the last look, or the robot moved since it (zoom, in records made before 2026-11-03: not a current view) |
| `bad_bbox` | zoom (records before 2026-11-03): the box lies outside the image, is too small, or is not four finite numbers |
| `unknown_record` | recall (records before 2026-11-03): none of the records named exists |
| `unknown_place` | routes (records before 2026-11-03): the goal place is not listed, or none was named before a destination was grounded |
| `no_start_pose` | you_are_here (records before 2026-11-03): the setting gives the method no start pose |
| `picture_bound` | the result's pictures would pass the session's image bound; they are not sent |
| `server_error` | the handler failed (an exception, or a broken store) |
| `bad_target` | walk: the point controller cannot make a leg toward the target (a pixel outside the view, no range) |
| `gate` | a call-order rule of the harness refused the call (mapnav_agent.rules); the problems name rule and code |
| `budget` | a run-ledger cap ended the trip during the call (its limit row is written before) |
| `trip_ended` | the trip ended during the call: the simulator ended the episode, or the executor failed |
| `no_map` | observe: the run withholds the map (a run that reads no map), so the map cannot be observed |
| `no_door` | open_door: the body's door policy found no closed door close in front of the robot (fw-27 (1)) |
| `bad_arguments` | observe: the value is not what its target takes (Jev's tool: one question and two or more different options, owner decision O85) |
