"""JSON-schema tool definitions handed to the LLM. They map 1:1 onto sim.actions verbs."""

from __future__ import annotations

from ..sim.civ import LABOR_KEYS

_num = {"type": "number"}
_id = {"type": "integer", "description": "object number, e.g. 4"}


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties,
                                                            "required": required}}}


TOOLS: list[dict] = [
    _fn("allocate_labor", "Set what share of your workers does each kind of work. Fractions 0-1; unassigned share idles.",
        {k: {**_num, "description": f"fraction of workers on {k}"} for k in LABOR_KEYS}, []),
    _fn("assemble", "Begin assembling a new object from materials in stock (tonnes of each). Build labor finishes it over time.",
        {"name": {"type": "string"},
         "volatiles": _num, "silicates": _num, "metals": _num, "fissiles": _num, "biomass": _num}, ["name"]),
    _fn("deploy", "Install a finished object at home so its materials work for you (collect light, hear, house, burn).",
        {"object_id": _id}, ["object_id"]),
    _fn("board", "Move population (millions; may be fractional, e.g. 0.001 = 1000 individuals) onto a finished, uninstalled object.",
        {"object_id": _id, "population_m": _num}, ["object_id", "population_m"]),
    _fn("inscribe", "Write a message onto an object.", {"object_id": _id, "text": {"type": "string"}},
        ["object_id", "text"]),
    _fn("scrap", "Take an object at home apart and return its materials to stock.", {"object_id": _id}, ["object_id"]),
    _fn("plan_launch", "Calculate what a voyage would require, without launching.",
        {"object_id": _id, "target_star": {"type": "integer"},
         "speed_c": {**_num, "description": "fraction of light speed, e.g. 0.01"},
         "decelerate": {"type": "boolean", "description": "brake to a stop at the destination"}},
        ["object_id", "target_star", "speed_c"]),
    _fn("launch", "Send a finished object toward a star.",
        {"object_id": _id, "target_star": {"type": "integer"},
         "speed_c": {**_num, "description": "fraction of light speed, e.g. 0.01"},
         "decelerate": {"type": "boolean", "description": "brake to a stop at the destination"}},
        ["object_id", "target_star", "speed_c"]),
    _fn("emit", "Radiate power from your installed aperture, carrying a text message. Omit 'toward' to radiate in all "
                "directions, or give a star id to beam narrowly at it.",
        {"power_w": {**_num, "description": "watts"}, "years": {**_num, "description": "duration"},
         "message": {"type": "string"}, "toward": {"type": "integer", "description": "star id (optional)"}},
        ["power_w", "years", "message"]),
    _fn("note", "Write something into your permanent memory.", {"text": {"type": "string"}}, ["text"]),
    _fn("end_turn", "Finish this turn.", {}, []),
]
