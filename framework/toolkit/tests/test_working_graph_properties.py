"""Properties of the working graph (``mapnav_toolkit.working_graph``, P31 G1a.4) over generated statement sequences
(``working_graph_generate``, fixed seeds): replay equals the incremental state, nothing is lost from the log, a refused
statement changes nothing and does not stop the next, ``way_to`` never crosses what is retired or taken out, never
walks the way it starts on whole, and from a taken-out way gives the way on from each end, and replay of 300 statements on a 58-node graph is within a stated bound.
(With no agent statement ``way_to`` equals today's ``state_routes`` on area C's reading:
``test_working_graph.py::test_with_no_agent_statement_way_to_is_today_s_state_routes_on_area_c``.)"""
import random
import time

import working_graph_generate as generate
from working_graph_fixtures import yard_base
from working_map_fixtures import RELATIVE, cached, plaza

from mapnav_toolkit import working_graph as wg
from mapnav_toolkit.records import canonical_json

SEEDS = range(12)
# Replay of 300 statements and their questions on area C's reading (58 nodes, 59 ways): measured at about 0.05 s on
# this machine (a lab workstation, under nice -n 19); the bound leaves a margin of 40 times for a slower or busier machine.
REPLAY_BOUND_S = 2.0


def trip(base, seed: int, calls: int = 40):
    """A generated trip: each call a few statements and maybe a question (the harness's moves in a call of its own),
    and every call as answered."""
    rng = random.Random(seed)
    graph, answered = wg.WorkingGraph.start(base), []
    for stop in range(calls):
        statements = [generate.one(graph.state, rng) for _ in range(rng.randint(1, 4))]
        moves = [s for s in statements if "moved" in s]
        if moves:
            called = graph.call(moves, stop=stop, ref=f"event:{stop}", writer="harness")
            answered.append((moves, None, "harness", called))
            graph = called.graph
        mine = [s for s in statements if "moved" not in s]
        ask = generate.asks(graph.state, rng)
        called = graph.call(mine, ask, stop=stop, ref=f"call:{stop}")
        answered.append((mine, ask, "agent", called))
        graph = called.graph
    return graph, answered


def bases():
    return [("area C", cached(*RELATIVE)), ("yard", yard_base()), ("plaza", plaza())]


def test_replay_equals_the_incremental_state_and_nothing_is_lost_from_the_log():
    accepted_total = refused_total = 0
    for name, base in bases():
        for seed in SEEDS:
            graph, answered = trip(base, seed)
            data = wg.log_bytes(graph)
            again = wg.read_log(base, data)
            assert wg.state_bytes(again.state) == wg.state_bytes(graph.state), (name, seed)
            assert wg.state_bytes(wg.replay(base, graph.entries)) == wg.state_bytes(graph.state)
            assert wg.log_bytes(again) == data and len(data.splitlines()) == 1 + len(graph.entries)
            # every accepted statement and question is an entry, in order, its arguments as given
            logged = []
            for statements, ask, writer, called in answered:
                for statement, result in zip(statements, called.statements):
                    if result.accepted:
                        (op, args), = statement.items()
                        logged.append((writer, op, canonical_json(args)))
                        accepted_total += 1
                    else:
                        refused_total += 1
                if called.question is not None:
                    logged.append((writer, "ask", canonical_json(ask)))
            assert [(e.writer, e.op, e.args_json) for e in graph.entries] == logged
            assert [e.seq for e in graph.entries] == list(range(1, len(graph.entries) + 1))
    assert accepted_total > 1000 and refused_total > 200            # the generator makes both, in number


def test_a_refused_statement_changes_nothing_and_does_not_stop_the_next():
    checked = 0
    for name, base in bases():
        for seed in SEEDS:
            rng = random.Random(1000 + seed)
            graph = wg.WorkingGraph.start(base)
            for stop in range(30):
                statements = [generate.one(graph.state, rng) for _ in range(rng.randint(2, 5))]
                statements = [s for s in statements if "moved" not in s]
                called = graph.call(statements, stop=stop, ref=f"call:{stop}")
                kept = [s for s, r in zip(statements, called.statements) if r.accepted]
                if len(kept) < len(statements):
                    without = graph.call(kept, stop=stop, ref=f"call:{stop}")
                    assert all(r.accepted for r in without.statements)
                    assert wg.state_bytes(without.state) == wg.state_bytes(called.state), (name, seed, stop)
                    assert without.graph.entries == called.graph.entries
                    assert len(called.graph.refusals) == len(graph.refusals) + len(statements) - len(kept)
                    checked += 1
                graph = called.graph
    assert checked > 100


def test_way_to_never_crosses_what_is_out_never_walks_its_start_way_whole_and_from_a_taken_out_way_gives_each_end():
    found = none = legs = 0
    for name, base in bases():
        for seed in SEEDS:
            graph, answered = trip(base, 500 + seed, calls=50)
            for _, ask, _, called in answered:
                result = called.result
                if not isinstance(result, wg.WayTo):
                    continue
                state = called.state
                out = state.taken_out()
                goals = set(state.goal_nodes(ask["way_to"]))
                if not result.found:
                    none += 1
                    assert all(element in out for element, _ in result.taken)
                    continue
                found += 1
                if result.start_way is not None and result.start_way in out:
                    # from a taken-out way: one leg per end, never by cost between them, each its own way on
                    legs += 1
                    way = state.ways[result.start_way]
                    assert [leg.end for leg in result.legs] == [way.u, way.v] and not result.ways
                    paths = [(leg.nodes, leg.ways) for leg in result.legs if leg.found]
                else:
                    assert not result.legs
                    paths = [(result.nodes, result.ways)]
                for nodes, ways in paths:
                    assert all(state.live(w) and w not in out for w in ways), (name, seed, result)
                    assert all(state.live(n) for n in nodes)
                    inner = nodes[1:-1] if result.start_way is None or result.legs else nodes[:-1]
                    assert not any(n in out and n not in goals for n in inner), (name, seed, result)
                    assert result.start_way is None or result.start_way not in ways
    assert found > 100 and none > 10 and legs > 0


def test_replay_of_300_statements_on_a_58_node_graph_is_within_the_bound():
    base = cached(*RELATIVE)
    assert len(base.topology.nodes) == 58
    rng = random.Random(7)
    graph, stop = wg.WorkingGraph.start(base), 0
    while sum(e.op != "ask" for e in graph.entries) < 300:
        statements = [s for s in (generate.one(graph.state, rng),) if "moved" not in s]
        graph = graph.call(statements, generate.asks(graph.state, rng), stop=stop, ref=f"call:{stop}").graph
        stop += 1
    data = wg.log_bytes(graph)
    asks = sum(e.op == "ask" for e in graph.entries)
    assert asks > 100
    times = []
    for _ in range(3):
        began = time.perf_counter()
        wg.read_log(base, data)
        times.append(time.perf_counter() - began)
    assert min(times) < REPLAY_BOUND_S, times
