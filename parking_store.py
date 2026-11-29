import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path


DATABASE = Path(__file__).with_name("parking.sqlite3")


@contextmanager
def connect(database=DATABASE):
    with closing(sqlite3.connect(database, timeout=3)) as db, db:
        db.row_factory = sqlite3.Row
        yield db


def initialize(database=DATABASE):
    with connect(database) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, recorded_at TEXT NOT NULL,
                source TEXT NOT NULL, plate TEXT NOT NULL,
                track_id INTEGER, confidence REAL,
                direction TEXT CHECK (direction IN ('in', 'out'))
            );
            CREATE TABLE IF NOT EXISTS spots (
                name TEXT PRIMARY KEY, track_id INTEGER, plate TEXT,
                occupied INTEGER NOT NULL DEFAULT 0
            );
        """)
        db.execute("BEGIN IMMEDIATE")
        columns = {column["name"] for column in db.execute("PRAGMA table_info(spots)")}
        if "occupied" not in columns:
            db.execute("ALTER TABLE spots ADD COLUMN occupied INTEGER NOT NULL DEFAULT 0")
            db.execute("UPDATE spots SET occupied = (track_id IS NOT NULL)")
        event_columns = {column["name"] for column in db.execute("PRAGMA table_info(events)")}
        if "direction" not in event_columns:
            db.execute("ALTER TABLE events ADD COLUMN direction TEXT CHECK (direction IN ('in', 'out'))")
        db.execute("CREATE INDEX IF NOT EXISTS events_plate_direction ON events(plate, id DESC) "
                   "WHERE direction IS NOT NULL")


def record_gate_passage(plate, confidence, database=DATABASE):
    with connect(database) as db:
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute(
            "SELECT direction FROM events WHERE plate = ? AND direction IS NOT NULL "
            "ORDER BY id DESC LIMIT 1", (plate,),
        ).fetchone()
        direction = "out" if previous and previous["direction"] == "in" else "in"
        db.execute(
            "INSERT INTO events (recorded_at, source, plate, confidence, direction) "
            "VALUES (?, 'gate', ?, ?, ?)",
            (datetime.now().astimezone().isoformat(timespec="seconds"), plate, confidence, direction),
        )
        return direction


def record_reads(source, readings, database=DATABASE):
    rows = [(datetime.now().astimezone().isoformat(timespec="seconds"),
             source, plate, track_id, confidence)
            for track_id, (plate, confidence) in readings.items() if plate]
    if rows:
        with connect(database) as db:
            db.executemany(
                "INSERT INTO events (recorded_at, source, plate, track_id, confidence) VALUES (?, ?, ?, ?, ?)",
                rows,
            )


def save_spots(names, parked, database=DATABASE):
    with connect(database) as db:
        db.execute("DELETE FROM spots")
        db.executemany("INSERT INTO spots (name, track_id, plate, occupied) VALUES (?, ?, ?, ?)", [
            (name, parked.get(name, {}).get("track_id"), parked.get(name, {}).get("plate"),
             int(name in parked))
            for name in names
        ])


def dashboard_data(database=DATABASE):
    with connect(database) as db:
        db.execute("BEGIN")
        spots = [dict(row) for row in db.execute("SELECT * FROM spots ORDER BY name")]
        events = [dict(row) for row in db.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT 100"
        )]
        count = db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        passages = db.execute("""
            SELECT e.plate, e.recorded_at, e.direction
            FROM events AS e
            JOIN (
                SELECT MAX(id) AS id FROM events WHERE direction IS NOT NULL GROUP BY plate
            ) AS latest ON latest.id = e.id
            ORDER BY e.id DESC
        """).fetchall()

    latest_by_plate = {row["plate"]: row for row in passages}
    parked_by_plate = {}
    for spot in spots:
        if spot["occupied"] and spot["plate"]:
            parked_by_plate.setdefault(spot["plate"], []).append(spot["name"])
    vehicles = [{
        "plate": row["plate"], "entered_at": row["recorded_at"],
        "spots": parked_by_plate.pop(row["plate"], []), "status": "in",
    } for row in passages if row["direction"] == "in"]
    for plate, names in sorted(parked_by_plate.items()):
        passage = latest_by_plate.get(plate)
        vehicles.append({"plate": plate, "entered_at": None, "spots": names,
                         "status": "conflict" if passage and passage["direction"] == "out" else "bay"})
    return {"spots": spots, "events": events, "event_count": count, "vehicles": vehicles}
