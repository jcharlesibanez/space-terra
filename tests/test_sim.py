import asyncio
import math

from space_terra.engine import RunConfig, Simulation
from space_terra.sim import physics as P
from space_terra.sim.world import World, WorldConfig


def two_civs(seed=3):
    w = World(WorldConfig(n_stars=5, seed=seed, mix={"sapient": 1.0}))
    a, b = list(w.civs.values())[:2]
    return w, a, b


def give_aperture(w, civ, metals=1e7):
    obj = w.new_object(civ, "dish", {"metals": metals}, built=True)
    obj.status = "deployed"


def test_star_count_is_clamped():
    assert RunConfig(n_stars=1).n_stars == 5
    assert RunConfig(n_stars=500).n_stars == 100


def test_same_seed_same_history():
    def run():
        sim = Simulation(RunConfig(n_stars=20, seed=11, agent="mock"), persist=False)
        asyncio.run(_ticks(sim, 60))
        return [(e.tick, e.kind, e.text) for e in sim.world.events]

    assert run() == run()


async def _ticks(sim, n):
    for _ in range(n):
        await sim.run_tick()


def test_nothing_outruns_light():
    w, a, b = two_civs()
    give_aperture(w, b)
    d = w.dist[a.star][b.star]
    w._emit(a.star, a.id, 1e18, 1.0, b.star, "hello", duration=1.0)
    while w.year + w.cfg.years_per_tick < d:
        w.advance()
        assert not any("hello" in m for m in b.inbox), "signal arrived before light could"
    for _ in range(3):
        w.advance()
    assert any("hello" in m for m in b.inbox)


def test_repeat_signals_reach_inbox_but_log_one_contact():
    w, a, b = two_civs()
    give_aperture(w, b)
    for _ in range(3):
        w._emit(a.star, a.id, 1e18, 1.0, b.star, "again", duration=1.0)
        w.advance()
    for _ in range(int(w.dist[a.star][b.star] / w.cfg.years_per_tick) + 3):
        w.advance()
    assert sum("again" in m for m in b.inbox) == 3
    contacts = [e for e in w.events if e.kind == "contact" and b.id in e.civs]
    assert len(contacts) == 1


def test_inverse_square():
    p1 = P.received_power_w(1e12, 1.0, 1.0, 100.0)
    p2 = P.received_power_w(1e12, 1.0, 2.0, 100.0)
    assert math.isclose(p1 / p2, 4.0)


def test_kinetic_energy_is_relativistic():
    assert P.kinetic_energy_pj(1.0, 0.99) > 7 * P.kinetic_energy_pj(1.0, 0.5)


def test_settlers_join_their_own_kind():
    w, a, b = two_civs()
    first = w.new_object(a, "ark", {"metals": 1e5, "volatiles": 1e6, "biomass": 1e6}, built=True)
    first.passengers_m, first.decelerate = 0.01, True
    first.status, first.target, first.launch_year, first.arrive_year, first.speed_c = "inflight", b.star, 0.0, 0.0, 0.01
    w._arrive(first)
    colony = [c for c in w.civs_at(b.star) if c.species is a.species]
    assert len(colony) == 1
    second = w.new_object(a, "ark2", {"metals": 1e5, "volatiles": 1e6, "biomass": 1e6}, built=True)
    second.passengers_m, second.decelerate = 0.01, True
    second.status, second.target, second.launch_year, second.arrive_year, second.speed_c = "inflight", b.star, 0.0, 0.0, 0.01
    before = colony[0].population_m
    w._arrive(second)
    assert [c for c in w.civs_at(b.star) if c.species is a.species] == colony
    assert colony[0].population_m > before


def test_tool_call_parser_is_lenient():
    from space_terra.agents.backends import parse_tool_call
    from space_terra.agents.tools import TOOLS

    xml = "<function=launch>\n<parameter=object_id>\n3\n</parameter>\n<parameter=speed_c>\n0.01\n<parameter=decelerate>\ntrue\n</function>"
    assert parse_tool_call(xml, TOOLS) == {"name": "launch", "arguments": {"object_id": 3, "speed_c": 0.01, "decelerate": True}}
    assert parse_tool_call('{"name": "note", "arguments": {"text": "hi"}}', TOOLS) == {"name": "note", "arguments": {"text": "hi"}}
    assert parse_tool_call("<function=note>\n<parameter=text>\nwe <3 stars\n</parameter>\n</function>", TOOLS)["arguments"] == {"text": "we <3 stars"}


def test_replay_reproduces_the_run(tmp_path):
    from space_terra.engine import list_runs, load_replay

    live = Simulation(RunConfig(n_stars=20, seed=4, agent="mock", runs_dir=str(tmp_path)))
    asyncio.run(_ticks(live, 150))
    original = [(e.tick, e.kind, e.text) for e in live.world.events]

    runs = list_runs(tmp_path)
    assert len(runs) == 1 and runs[0]["ticks"] == 150
    cfg, ticks = load_replay(runs[0]["dir"])
    replay = Simulation(cfg, persist=False, replay=ticks)
    replay.replay_speed = 1e9
    asyncio.run(_ticks(replay, 150))
    assert replay.divergences == 0
    assert [(e.tick, e.kind, e.text) for e in replay.world.events] == original


def test_parser_recovers_value_without_parameter_tag():
    from space_terra.agents.backends import parse_tool_call
    from space_terra.agents.tools import TOOLS

    body = "\n<function=note>\nYear 0: we looked up.\n</parameter>\n</function>\n"
    assert parse_tool_call(body, TOOLS) == {"name": "note", "arguments": {"text": "Year 0: we looked up."}}


def test_plain_summary_and_record():
    from space_terra.agents.summary import plain_summary, recent_record

    sim = Simulation(RunConfig(n_stars=15, seed=2, agent="mock"), persist=False)
    asyncio.run(_ticks(sim, 30))
    civ = sim.world.living_civs()[0]
    text = plain_summary(sim.world, civ)
    assert civ.name in text and "turns" in text
    assert f"Civilization: the {civ.name}" in recent_record(sim.world, civ)
