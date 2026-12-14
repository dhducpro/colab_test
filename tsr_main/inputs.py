"""Load 30 Li-Lim adaptations for PDP-CR. See inputs.json for source hashes."""

import json
from math import dist
from pathlib import Path

from pdpcr.core import Instance


_DATA = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
_CASES = {row["name"]: row for row in _DATA["instances"]}
NAMES = list(_CASES)
PILOT = ["lc102", "lr102", "lrc102", "lc1_2_1", "lr1_2_1", "lrc1_2_1"]


def load(name: str) -> Instance:
    """Build an independent instance with a shared start/end depot.

    Task i uses its pickup-to-delivery distance for processing. Entry (i, j)
    is the distance from delivery i to pickup j, including unused self-arcs.
    """
    case = _CASES[name.lower()]
    robots = _DATA["provenance"]["robots"]
    depot = case["depot"]
    jobs = case["tasks"]
    pickups = [depot] + [job[:2] for job in jobs] + [depot]
    deliveries = [depot] + [job[2:4] for job in jobs] + [depot]
    return Instance(
        name=case["name"],
        robots=robots,
        requirements=[robots] + [job[4] for job in jobs] + [robots],
        processing=[dist(p, d) for p, d in zip(pickups, deliveries)],
        travel=[[dist(d, p) for p in pickups] for d in deliveries],
    )
