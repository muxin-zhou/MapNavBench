"""Frozen input schemas from stage2.phase3_localizers_mcp/1 (8 Dec 2026); words DRAFT."""

ANCHOR_SCHEMA = {'type': 'object',
 'additionalProperties': False,
 'properties': {'xy': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                'heading_deg': {'type': 'number', 'minimum': -360, 'maximum': 360},
                'm_per_px': {'type': 'number', 'exclusiveMinimum': 0},
                'sd_px': {'type': 'number', 'minimum': 0}},
 'dependentRequired': {'xy': ['heading_deg', 'm_per_px']}}

MATCH_SCHEMA = {'type': 'object',
 'additionalProperties': False,
 'properties': {'k': {'type': 'integer', 'minimum': 1, 'maximum': 5},
                'prior': {'type': 'object',
                          'additionalProperties': False,
                          'required': ['xy', 'sd_px'],
                          'properties': {'xy': {'type': 'array',
                                                'items': {'type': 'number'},
                                                'minItems': 2,
                                                'maxItems': 2},
                                         'sd_px': {'type': 'number', 'exclusiveMinimum': 0}}},
                'm_per_px': {'type': 'number', 'exclusiveMinimum': 0}}}

TRACE_SCHEMA = {'type': 'object',
 'additionalProperties': False,
 'required': ['seed', 'captures'],
 'properties': {'seed': {'type': 'integer', 'minimum': 0, 'maximum': 4294967295},
                'captures': {'type': 'array',
                             'minItems': 1,
                             'items': {'type': 'object',
                                       'additionalProperties': False,
                                       'required': ['t_s', 'x_m', 'y_m', 'yaw_rad'],
                                       'properties': {'t_s': {'type': 'number'},
                                                      'x_m': {'type': 'number'},
                                                      'y_m': {'type': 'number'},
                                                      'yaw_rad': {'type': 'number'}}}}}}
