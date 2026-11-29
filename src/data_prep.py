"""Loads a ROADEF2009 instance (data/<set>/<name>/) into the inputs AirlineEnv expects:

flights   [{"id", "origin", "dest", "start", "pass", "total_ticket_price"}, ...] sorted by start
planes    {aircraft_id: {"fixed_cost", "hourly_cost", "initial_airport", "seats", "speed"}}
airports  sorted IATA codes used by flights and planes
dist      {(origin, dest): km}
"""

import random
from collections import defaultdict
from pathlib import Path

from src.utils.dist import create_dist_dict_from_airports

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# ROADEF gives no speeds, so each aircraft family gets an average cruise speed (km/h).
FAMILY_SPEED_KMH = {
    "Airbus": 840,
    "AirbusBig": 880,
    "AirbusSmall": 830,
    "BoeingBig": 880,
    "BoeingSmall": 830,
    "BAE": 750,
    "CRJ": 810,
    "ERJ": 830,
    "Fokker": 845,
}

Instance = tuple[list[dict], dict[str, dict], list[str], dict[tuple[str, str], float]]


def _rows(path: Path) -> list[list[str]]:
    """Whitespace-separated rows of a raw ROADEF file (the closing '#' line is skipped)."""
    with open(path, encoding="utf-8") as f:
        return [line.split() for line in f if line.strip() and not line.startswith("#")]


def _minutes(time: str) -> int:
    """'HH:MM' or 'HH:MM+D' (D days later) -> minutes from the start of day 0."""
    hhmm, _, days = time.partition("+")
    hh, mm = hhmm.split(":")
    return int(days or 0) * 1440 + int(hh) * 60 + int(mm)


def load_instance(name: str) -> Instance:
    """Loads e.g. "A01_6088570" from wherever it sits under data/."""
    instance_dir = next((p.parent for p in DATA_DIR.glob(f"**/{name}/flights.csv")), None)
    if instance_dir is None:
        raise FileNotFoundError(f"No ROADEF instance {name!r} under {DATA_DIR}")

    # Each itinerary's revenue (price x passengers) is split evenly over its legs.
    # Row: id, type, price, passengers, then (flight_id, date, cabin) per leg.
    revenue, passengers = defaultdict(float), defaultdict(int)
    for _, _, price, n_pass, *legs in _rows(instance_dir / "itineraries.csv"):
        leg_ids = [int(fid) for fid in legs[::3]]
        for fid in leg_ids:
            revenue[fid] += float(price) * int(n_pass) / len(leg_ids)
            passengers[fid] += int(n_pass)

    # Row: id, origin, destination, departure, arrival, rotation
    flights = sorted(
        (
            {
                "id": int(fid),
                "origin": origin,
                "dest": dest,
                "start": _minutes(dep),
                "pass": max(1, passengers[int(fid)]),
                "total_ticket_price": revenue[int(fid)],
            }
            for fid, origin, dest, dep, *_ in _rows(instance_dir / "flights.csv")
        ),
        key=lambda f: f["start"],
    )

    # Row: id, type, family, F/B/E seats, fixed cost, hourly cost, 2x turnaround, airport, maintenance
    planes = {}
    for plane_id, _, family, seats, fixed, hourly, _, _, airport, *_ in _rows(instance_dir / "aircraft.csv"):
        n_seats = sum(int(s) for s in seats.split("/"))
        if n_seats > 0:  # skips TranspCom placeholders (-1/-1/-1)
            planes[plane_id] = {
                "fixed_cost": float(fixed),
                "hourly_cost": float(hourly),
                "initial_airport": airport,
                "seats": n_seats,
                "speed": float(FAMILY_SPEED_KMH[family]),
            }

    airports = _airports(flights, planes)
    return flights, planes, airports, create_dist_dict_from_airports(airports)


def random_sample(instance: Instance, n_flights: int, n_planes: int, seed: int | None = None) -> Instance:
    """
    Randomly sampled (without replacement) sub-instance with n_flights flights and n_planes planes (dist stays the full one).
    Note: sampled flights are sorted by start time, but the sampled planes are not sorted.
    """
    flights, planes, _, dist = instance
    rng = random.Random(seed)
    flights = sorted(rng.sample(flights, min(n_flights, len(flights))), key=lambda f: f["start"])
    planes = {pid: planes[pid] for pid in rng.sample(list(planes), min(n_planes, len(planes)))}
    return flights, planes, _airports(flights, planes), dist


def _airports(flights: list[dict], planes: dict[str, dict]) -> list[str]:
    return sorted(
        {f["origin"] for f in flights} | {f["dest"] for f in flights} | {p["initial_airport"] for p in planes.values()}
    )
