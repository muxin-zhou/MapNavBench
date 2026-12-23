"""The map2world tools over an env server (mip_nav.env.Map2WorldEnv): the agent calls two functions, and they call the rest.

    agent -> observe(target) -> "world", "map": the env's look and map
                             -> any other target: a tool of an outside MCP server (inside.py)
          -> step(actions)   -> walk, turn, declare_arrival: action primitives, each the env's act
                             -> any other action: a tool of an outside MCP server, whose answer is action primitives
             every action primitive -> the env -> the point controller -> the simulator

The Minimal interface is ``[map2world.observe, map2world.step]``; mip_nav's owned map (``working_map=graph``, P31) adds a third,
``map2world.map`` (map(do, ask): the agent's own map, which moves nothing), by override, so no cell names it. A cell attaches an outside tool with its switch ``inside`` and the
words the model reads for it (mip/configs/experiments/map2world_free_tool.yaml), and no other file. The agent never sees a
position (but in the oracle level, labelled as such), truth or a budget.
"""
