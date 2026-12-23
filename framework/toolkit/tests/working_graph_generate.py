"""Generated statement sequences for the working graph's property tests (``test_working_graph_properties.py``): a
fixed seed gives a fixed sequence, valid and invalid statements mixed, over any seed reading."""
import random

NAMES = ("kind", "status", "wet", "door", "width")
VALUES = ("stairs", "walkway", "open_area", "closed", "narrow", True, False, 1, 0.5, "no")


def statements(state, rng: random.Random, count: int):
    """``count`` statements, one at a time, each made from the state before it (``state`` is called for it)."""
    for _ in range(count):
        yield one(state(), rng)


def one(st, rng: random.Random) -> dict:
    nodes = list(st.nodes) or ["none"]
    ways = list(st.ways) or ["none"]
    regions = list(st.regions)
    elements = nodes + ways + regions
    width, height = st.base.picture
    roll = rng.random()
    if roll < 0.03:
        return {rng.choice(("fly", "at", "set")): rng.choice((None, 3, "x", {"bad": 1}))}     # mostly refused
    if roll < 0.15:
        kind = rng.random()
        if kind < 0.4:
            return {"at": {"node": rng.choice(nodes)}}
        if kind < 0.7:
            args = {"way": rng.choice(ways)}
            if rng.random() < 0.5:
                args["fraction"] = rng.choice((0.1, 0.25, 0.5, 0.97, 0.0, 1.5))
            return {"at": args}
        return {"at": {"point": [rng.uniform(-5, width + 5), rng.uniform(0, height)]}}
    if roll < 0.40:
        value = rng.choice(VALUES + (None,))
        args = {"on": rng.choice(elements + ["ghost"]), "name": rng.choice(NAMES), "value": value}
        if value is not None or rng.random() < 0.3:
            args["known"] = rng.choice(("seen", "tried", "guess", "map"))
        return {"set": args}
    if roll < 0.52:
        return {"judge": {"on": rng.choice(elements), "for_me": rng.choice(("yes", "no", "unknown", "maybe"))}}
    if roll < 0.62:
        args = {"on": rng.choice(elements)}
        if rng.random() < 0.4:
            args["back"] = True
        return {"retire": args}
    if roll < 0.72:
        fact = {rng.choice(NAMES): rng.choice(VALUES)}
        return {"rule": {"drop": fact} if rng.random() < 0.3 else {"avoid": fact}}
    if roll < 0.84:
        kind = rng.random()
        if kind < 0.35:
            return {"add": {"node": [rng.uniform(0, width), rng.uniform(0, height)], "name": f"spot {rng.randrange(9)}"}}
        if kind < 0.8:
            args = {"way": [rng.choice(nodes), rng.choice(nodes)]}
            if rng.random() < 0.5:
                args["facts"], args["known"] = {"kind": rng.choice(VALUES)}, "seen"
            return {"add": args}
        return {"add": {"region": rng.sample(elements[:len(nodes) + len(ways)], k=min(3, len(nodes))),
                        "name": "wing"}}
    if roll < 0.92:
        return {"move": {"node": rng.choice(nodes), "point": [rng.uniform(0, width), rng.uniform(0, height)]}}
    return {"moved": {"turn_deg": rng.choice((None, 15, -90)), "walked_m": rng.choice((None, 0, 2.5, 7))}}


def asks(st, rng: random.Random):
    if rng.random() < 0.5:
        return None
    if rng.random() < 0.3:
        return {"here": True}
    goals = list(st.nodes) + list(st.places)
    return {"way_to": rng.choice(goals)}
