"""What the studio has made and what happened to it. One SQLite file under ``.rin/studio``.

An episode is one video. Its state says where it is:

    queued     asked for; nothing written or spent yet
    writing    Rin is writing the story
    filming    clips are being generated (this is the step that costs money)
    editing    clips, narration and captions are being put together
    review     finished and waiting for you to watch it
    approved   you said post it
    posting    uploading
    posted     live; first-day numbers are being collected
    scored     the first day is in and has a score
    waiting    cannot continue until something outside changes (budget, a key, sign-in)
    failed     stopped with a reason; "Try again" picks up where it stopped
    discarded  you threw it away
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time

IN_WORKS = ("queued", "writing", "filming", "editing", "approved", "posting")
NEEDS_YOU = ("review", "waiting", "failed")
LIVE = ("posted", "scored")
RESUMABLE = ("writing", "filming", "editing", "posting")
_JSON_FIELDS = {"attrs", "plan", "bible", "comments"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS series (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL DEFAULT '', bible TEXT NOT NULL DEFAULT '{}',
    attrs TEXT NOT NULL DEFAULT '{}', created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY, series_id INTEGER, number INTEGER NOT NULL DEFAULT 1, parent_id INTEGER,
    state TEXT NOT NULL, stage TEXT NOT NULL DEFAULT '', detail TEXT NOT NULL DEFAULT '', resume TEXT NOT NULL DEFAULT '',
    premise TEXT NOT NULL DEFAULT '', mode TEXT NOT NULL DEFAULT '', why TEXT NOT NULL DEFAULT '',
    attrs TEXT NOT NULL DEFAULT '{}', title TEXT NOT NULL DEFAULT '', plan TEXT NOT NULL DEFAULT '{}',
    video TEXT NOT NULL DEFAULT '', seconds REAL NOT NULL DEFAULT 0, requested_by TEXT NOT NULL DEFAULT 'you',
    created_at REAL NOT NULL, updated_at REAL NOT NULL, score REAL, scored_at REAL,
    kind TEXT NOT NULL DEFAULT 'story');
CREATE TABLE IF NOT EXISTS shots (
    episode_id INTEGER NOT NULL, idx INTEGER NOT NULL, prompt TEXT NOT NULL DEFAULT '', narration TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT 'pending', request TEXT NOT NULL DEFAULT '', file TEXT NOT NULL DEFAULT '',
    seconds REAL NOT NULL DEFAULT 0, error TEXT NOT NULL DEFAULT '', sent_at REAL, PRIMARY KEY (episode_id, idx));
CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY, episode_id INTEGER NOT NULL, platform TEXT NOT NULL, state TEXT NOT NULL,
    remote_id TEXT NOT NULL DEFAULT '', url TEXT NOT NULL DEFAULT '', session TEXT NOT NULL DEFAULT '',
    privacy TEXT NOT NULL DEFAULT '', posted_at REAL, score REAL, detail TEXT NOT NULL DEFAULT '',
    comments TEXT NOT NULL DEFAULT '[]', done INTEGER NOT NULL DEFAULT 0, UNIQUE (episode_id, platform));
CREATE TABLE IF NOT EXISTS metrics (
    post_id INTEGER NOT NULL, at REAL NOT NULL, hours REAL NOT NULL, views INTEGER NOT NULL DEFAULT 0,
    likes INTEGER NOT NULL DEFAULT 0, comments INTEGER NOT NULL DEFAULT 0, watched_pct REAL, watched_seconds REAL);
CREATE TABLE IF NOT EXISTS spend (
    id INTEGER PRIMARY KEY, at REAL NOT NULL, episode_id INTEGER NOT NULL, shot INTEGER NOT NULL, usd REAL NOT NULL,
    what TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, episode_id INTEGER NOT NULL, at REAL NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def studio_dir(root) -> Path:
    path = Path(root).resolve() / ".rin" / "studio"
    path.mkdir(parents=True, exist_ok=True)
    return path


def episode_dir(root, episode_id: int) -> Path:
    path = studio_dir(root) / "episodes" / str(int(episode_id))
    path.mkdir(parents=True, exist_ok=True)
    return path


def series_dir(root, series_id: int) -> Path:
    path = studio_dir(root) / "series" / str(int(series_id))
    path.mkdir(parents=True, exist_ok=True)
    return path


def day_start(now: float | None = None) -> float:
    """Midnight today, local time: the budget and the per-day count reset here."""
    moment = time.localtime(time.time() if now is None else now)
    return time.mktime((moment.tm_year, moment.tm_mon, moment.tm_mday, 0, 0, 0, 0, 0, -1))


def _decode(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    item = dict(row)
    for key in _JSON_FIELDS & item.keys():
        try:
            item[key] = json.loads(item[key] or "null")
        except ValueError:
            item[key] = None
        if item[key] is None:
            item[key] = [] if key == "comments" else {}
    return item


def _encode(fields: dict) -> dict:
    return {key: json.dumps(value, ensure_ascii=False) if key in _JSON_FIELDS else value for key, value in fields.items()}


class StudioStore:
    def __init__(self, root, *, clock=time.time):
        self.root = Path(root).resolve()
        self.path = studio_dir(self.root) / "studio.db"
        self.clock = clock
        with self._db() as db:
            db.executescript(_SCHEMA)
            if "kind" not in {row[1] for row in db.execute("PRAGMA table_info(episodes)")}:      # studios made before explainers
                db.execute("ALTER TABLE episodes ADD COLUMN kind TEXT NOT NULL DEFAULT 'story'")

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            with db:
                yield db
        finally:
            db.close()

    # ---- episodes ---------------------------------------------------------------------

    def request(self, premise: str = "", *, requested_by: str = "you", kind: str = "story") -> int:
        """Ask for one video of a kind. Nothing is written or spent until the worker picks it up."""
        now = self.clock()
        with self._db() as db:
            cursor = db.execute(
                "INSERT INTO episodes (state, detail, premise, requested_by, created_at, updated_at, kind) "
                "VALUES (?,?,?,?,?,?,?)",
                ("queued", "Waiting for Rin to start.", str(premise or "").strip()[:600], requested_by, now, now,
                 kind if kind in ("story", "explainer") else "story"))
            episode_id = cursor.lastrowid
            db.execute("INSERT INTO events (episode_id, at, text) VALUES (?,?,?)",
                       (episode_id, now, "You asked for a video." if requested_by == "you" else "Rin decided to make a video."))
        return episode_id

    def get(self, episode_id: int) -> dict | None:
        with self._db() as db:
            return _decode(db.execute("SELECT * FROM episodes WHERE id = ?", (episode_id,)).fetchone())

    def list(self, states=None, *, limit: int = 300) -> list[dict]:
        query, args = "SELECT * FROM episodes", []
        if states:
            query += f" WHERE state IN ({','.join('?' * len(states))})"
            args = list(states)
        with self._db() as db:
            return [_decode(row) for row in db.execute(query + " ORDER BY id DESC LIMIT ?", (*args, limit))]

    def oldest(self, states) -> dict | None:
        with self._db() as db:
            return _decode(db.execute(
                f"SELECT * FROM episodes WHERE state IN ({','.join('?' * len(states))}) ORDER BY id LIMIT 1",
                tuple(states)).fetchone())

    def update(self, episode_id: int, **fields) -> None:
        fields = _encode({**fields, "updated_at": self.clock()})
        with self._db() as db:
            db.execute(f"UPDATE episodes SET {', '.join(f'{key} = ?' for key in fields)} WHERE id = ?",
                       (*fields.values(), episode_id))

    def move(self, episode_id: int, state: str, detail: str = "", *, stage: str = "", resume: str = "",
             note: str | None = None) -> None:
        """Change an episode's state and say why in words the page can show."""
        self.update(episode_id, state=state, detail=detail, stage=stage, resume=resume)
        self.note(episode_id, note if note is not None else detail)

    def note(self, episode_id: int, text: str) -> None:
        if text:
            with self._db() as db:
                db.execute("INSERT INTO events (episode_id, at, text) VALUES (?,?,?)", (episode_id, self.clock(), text))

    def events(self, episode_id: int) -> list[dict]:
        with self._db() as db:
            return [dict(row) for row in db.execute(
                "SELECT at, text FROM events WHERE episode_id = ? ORDER BY id", (episode_id,))]

    def counts(self) -> dict:
        with self._db() as db:
            by_state = {row["state"]: row["n"] for row in db.execute("SELECT state, COUNT(*) AS n FROM episodes GROUP BY state")}
        return {"by_state": by_state, "works": sum(by_state.get(state, 0) for state in IN_WORKS),
                "needs_you": sum(by_state.get(state, 0) for state in NEEDS_YOU),
                "live": sum(by_state.get(state, 0) for state in LIVE)}

    def made_of(self, kind: str) -> int:
        """How many kept videos of a kind exist (for making the two kinds in turn)."""
        with self._db() as db:
            return int(db.execute("SELECT COUNT(*) FROM episodes WHERE kind = ? AND state != 'discarded'", (kind,)).fetchone()[0])

    def started_since(self, since: float, *, requested_by: str | None = None) -> int:
        query, args = "SELECT COUNT(*) FROM episodes WHERE created_at >= ? AND state != 'discarded'", [since]
        if requested_by:
            query += " AND requested_by = ?"
            args.append(requested_by)
        with self._db() as db:
            return int(db.execute(query, args).fetchone()[0])

    # ---- series -----------------------------------------------------------------------

    def create_series(self, title: str, bible: dict, attrs: dict) -> int:
        with self._db() as db:
            return db.execute("INSERT INTO series (title, bible, attrs, created_at) VALUES (?,?,?,?)",
                              (title, json.dumps(bible, ensure_ascii=False), json.dumps(attrs), self.clock())).lastrowid

    def series(self, series_id) -> dict | None:
        if not series_id:
            return None
        with self._db() as db:
            return _decode(db.execute("SELECT * FROM series WHERE id = ?", (series_id,)).fetchone())

    def update_series(self, series_id, **fields) -> None:
        fields = _encode(fields)
        with self._db() as db:
            db.execute(f"UPDATE series SET {', '.join(f'{key} = ?' for key in fields)} WHERE id = ?",
                       (*fields.values(), series_id))

    def series_episodes(self, series_id) -> list[dict]:
        """Every kept episode of a series, first to last."""
        with self._db() as db:
            return [_decode(row) for row in db.execute(
                "SELECT * FROM episodes WHERE series_id = ? AND state != 'discarded' ORDER BY number, id", (series_id,))]

    # ---- shots ------------------------------------------------------------------------

    def save_shots(self, episode_id: int, shots: list[dict]) -> None:
        """Replace the shot list of an episode that has not been filmed yet."""
        with self._db() as db:
            db.execute("DELETE FROM shots WHERE episode_id = ?", (episode_id,))
            db.executemany("INSERT INTO shots (episode_id, idx, prompt, narration) VALUES (?,?,?,?)",
                           [(episode_id, index, shot["prompt"], shot.get("narration", "")) for index, shot in enumerate(shots)])

    def shots(self, episode_id: int) -> list[dict]:
        with self._db() as db:
            rows = [dict(row) for row in db.execute("SELECT * FROM shots WHERE episode_id = ? ORDER BY idx", (episode_id,))]
        for row in rows:
            try:
                row["request"] = json.loads(row["request"]) if row["request"] else {}
            except ValueError:
                row["request"] = {}
        return rows

    def update_shot(self, episode_id: int, index: int, **fields) -> None:
        if "request" in fields:
            fields["request"] = json.dumps(fields["request"])
        with self._db() as db:
            db.execute(f"UPDATE shots SET {', '.join(f'{key} = ?' for key in fields)} WHERE episode_id = ? AND idx = ?",
                       (*fields.values(), episode_id, index))

    # ---- money ------------------------------------------------------------------------

    def charge(self, episode_id: int, shot: int, usd: float, what: str) -> None:
        with self._db() as db:
            db.execute("INSERT INTO spend (at, episode_id, shot, usd, what) VALUES (?,?,?,?,?)",
                       (self.clock(), episode_id, shot, float(usd), what))

    def refund(self, episode_id: int, shot: int) -> None:
        """A clip the service did not deliver is not counted against the budget."""
        with self._db() as db:
            db.execute("DELETE FROM spend WHERE id = (SELECT MAX(id) FROM spend WHERE episode_id = ? AND shot = ?)",
                       (episode_id, shot))

    def spent(self, *, since: float | None = None, episode_id: int | None = None) -> float:
        query, args = "SELECT COALESCE(SUM(usd), 0) FROM spend WHERE 1 = 1", []
        if since is not None:
            query += " AND at >= ?"
            args.append(since)
        if episode_id is not None:
            query += " AND episode_id = ?"
            args.append(episode_id)
        with self._db() as db:
            return float(db.execute(query, args).fetchone()[0])

    # ---- posts and their numbers ------------------------------------------------------

    def add_post(self, episode_id: int, platform: str, **fields) -> int:
        """The one post of an episode on a platform; calling again returns the same post."""
        with self._db() as db:
            db.execute("INSERT OR IGNORE INTO posts (episode_id, platform, state) VALUES (?,?,?)",
                       (episode_id, platform, "uploading"))
            post_id = db.execute("SELECT id FROM posts WHERE episode_id = ? AND platform = ?",
                                 (episode_id, platform)).fetchone()[0]
        if fields:
            self.update_post(post_id, **fields)
        return post_id

    def update_post(self, post_id: int, **fields) -> None:
        fields = _encode(fields)
        with self._db() as db:
            db.execute(f"UPDATE posts SET {', '.join(f'{key} = ?' for key in fields)} WHERE id = ?", (*fields.values(), post_id))

    def posts(self, *, episode_id: int | None = None, state: str | None = None, open_only: bool = False) -> list[dict]:
        query, args = "SELECT * FROM posts WHERE 1 = 1", []
        if episode_id is not None:
            query += " AND episode_id = ?"
            args.append(episode_id)
        if state:
            query += " AND state = ?"
            args.append(state)
        if open_only:
            query += " AND done = 0"
        with self._db() as db:
            return [_decode(row) for row in db.execute(query + " ORDER BY id", args)]

    def add_metrics(self, post_id: int, *, hours: float, views: int, likes: int, comments: int,
                    watched_pct: float | None = None, watched_seconds: float | None = None) -> None:
        with self._db() as db:
            db.execute("INSERT INTO metrics (post_id, at, hours, views, likes, comments, watched_pct, watched_seconds) "
                       "VALUES (?,?,?,?,?,?,?,?)",
                       (post_id, self.clock(), hours, int(views), int(likes), int(comments), watched_pct, watched_seconds))

    def metrics(self, post_id: int) -> list[dict]:
        with self._db() as db:
            return [dict(row) for row in db.execute("SELECT * FROM metrics WHERE post_id = ? ORDER BY hours, at", (post_id,))]

    # ---- small facts ------------------------------------------------------------------

    def meta(self, key: str, default: str = "") -> str:
        with self._db() as db:
            row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key: str, value) -> None:
        with self._db() as db:
            db.execute("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                       (key, str(value)))
