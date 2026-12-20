"""How Rin learns from the first day, and how she decides what to make next.

Every story is tagged on four dimensions (genre, hook, look, ending). A posted video
gets a first-day score between 0 and 1; each tag value keeps a running tally of the
scores of the videos that used it. The next video is one of:

    continue   the best recent episode did clearly better than usual: make its next part
    repeat     a new story built from the tag values with the best record (Thompson
               sampling, so a value with two lucky results does not win forever)
    explore    a new story from the values she has tried least

With a few videos a day the numbers are noisy, so the share of "explore" videos stays
fixed (30% by default) and everything is exploration until three videos have a score.
"""
from __future__ import annotations

import random
import statistics

DIMENSIONS = {
    "genre": ("mystery", "science fiction", "fantasy", "eerie", "cozy slice of life", "comedy", "adventure", "heartwarming"),
    "hook": ("cold open in danger", "a question to the viewer", "a strange object", "a countdown",
             "a secret revealed", "something that should not exist"),
    "look": ("anime", "painterly illustration", "cinematic realism", "claymation", "retro pixel art", "noir"),
    "ending": ("cliffhanger", "twist", "viewer chooses what happens next", "quiet resolution"),
}
# An explainer is tagged on the same four questions, with its own answers: "genre" is the angle it takes.
EXPLAINER_DIMENSIONS = {
    "genre": ("how it works", "how it is made", "one thing versus another", "why it exists", "myth versus fact",
              "what goes wrong"),
    "hook": ("a surprising number", "a question to the viewer", "a common mistake", "a comparison of scale",
             "a myth stated then broken"),
    "look": ("macro realism", "3D cutaway", "isometric miniature", "claymation", "painterly illustration",
             "retro pixel art"),
    "ending": ("viewer chooses what happens next", "a one-line takeaway", "a bigger question", "a practical tip"),
}
KINDS = {"story": DIMENSIONS, "explainer": EXPLAINER_DIMENSIONS}
KIND_TEXT = {"story": "story", "explainer": "explainer"}
DIMENSION_TEXT = {"story": {"genre": "genre", "hook": "hook", "look": "look", "ending": "ending"},
                  "explainer": {"genre": "angle", "hook": "hook", "look": "look", "ending": "ending"}}


def dimensions(kind: str) -> dict:
    """The tag vocabulary of a kind of video ('story' when the kind is unknown)."""
    return KINDS.get(kind, DIMENSIONS)


def kind_of(episode: dict) -> str:
    return episode.get("kind") or "story"


# A tag only helps when it fits the genre it is paired with. These pairings are never chosen: a cozy
# story that opens in danger, or a heartwarming one shot as noir, asks the writer for two stories at once.
CLASHES = {
    "cozy slice of life": {"hook": {"cold open in danger", "a countdown", "something that should not exist"},
                           "look": {"noir"}},
    "heartwarming": {"hook": {"cold open in danger", "a countdown", "something that should not exist"}, "look": {"noir"}},
    "comedy": {"hook": {"cold open in danger"}, "look": {"noir"}, "ending": {"quiet resolution"}},
    "eerie": {"look": {"claymation"}, "ending": {"quiet resolution"}},
    "fantasy": {"look": {"noir"}},
    "adventure": {"look": {"noir"}, "ending": {"quiet resolution"}},
}
MIN_SCORED = 3            # below this everything is exploration
CONTINUE_SCORE = 0.6      # a first day at least this good can earn a next part
MAX_PARTS = 8             # a series ends here even when it keeps doing well
RECENT_SECONDS = 14 * 86400
SCORE_AFTER_HOURS = 24.0
STOP_AFTER_HOURS = 72.0


# ---- first-day score ----------------------------------------------------------------------

def first_day(snapshots: list[dict]) -> dict | None:
    """Views, likes and comments at the 24-hour mark, from the readings taken around it.

    None until a reading at or after 24 hours exists. ``late`` is set when that reading
    came well after 24 hours with nothing earlier to measure against, so the numbers
    cover more than one day.
    """
    after = [row for row in snapshots if row["hours"] >= SCORE_AFTER_HOURS]
    if not after:
        return None
    first = after[0]
    before = [row for row in snapshots if row["hours"] < SCORE_AFTER_HOURS]
    result = {key: float(first[key] or 0) for key in ("views", "likes", "comments")}
    late = False
    if first["hours"] > SCORE_AFTER_HOURS + 0.5:
        if before:
            earlier = before[-1]
            share = (SCORE_AFTER_HOURS - earlier["hours"]) / (first["hours"] - earlier["hours"])
            for key in result:
                result[key] = float(earlier[key] or 0) + share * (float(first[key] or 0) - float(earlier[key] or 0))
        else:
            late = first["hours"] > 30
    watched = [row["watched_pct"] for row in snapshots if row.get("watched_pct") is not None]
    return {**result, "watched_pct": watched[-1] if watched else None, "late": late, "hours": first["hours"]}


def score(day: dict, usual_views: float) -> float:
    """0..1. Half reach against Rin's own usual first day, the rest how it held attention.

    reach      views / (views + usual): 0.5 at her median, towards 1 well above it
    retention  average share of the video watched (YouTube reports it a day or two late)
    response   likes and comments per view; a comment counts four times a like
    """
    views = max(0.0, day["views"])
    reach = views / (views + max(1.0, usual_views))
    rate = (day["likes"] + 4 * day["comments"]) / max(views, 50.0)
    response = rate / (rate + 0.05)
    if day.get("watched_pct") is None:
        return round(0.7 * reach + 0.3 * response, 4)
    retention = min(1.0, max(0.0, day["watched_pct"] / 100.0))
    return round(0.5 * reach + 0.3 * retention + 0.2 * response, 4)


def usual_views(first_days: list[dict]) -> float:
    """The median first-day views of the other videos on the platform (1 when there are none)."""
    values = [day["views"] for day in first_days if day]
    return float(statistics.median(values)) if values else 1.0


# ---- what the tags have earned ------------------------------------------------------------

def record(episodes: list[dict], kind: str = "story") -> dict:
    """{dimension: {value: {"made", "scored", "mean", "alpha", "beta"}}} over the kept episodes of one kind."""
    table = {dimension: {value: {"made": 0, "scored": 0, "total": 0.0} for value in values}
             for dimension, values in dimensions(kind).items()}
    for episode in episodes:
        if episode["state"] == "discarded" or kind_of(episode) != kind:
            continue
        for dimension, value in (episode.get("attrs") or {}).items():
            cell = table.get(dimension, {}).get(value)
            if cell is None:
                continue
            cell["made"] += 1
            if episode.get("score") is not None:
                cell["scored"] += 1
                cell["total"] += float(episode["score"])
    for values in table.values():
        for cell in values.values():
            cell["mean"] = round(cell["total"] / cell["scored"], 3) if cell["scored"] else None
            cell["alpha"] = 1.0 + cell["total"]
            cell["beta"] = 1.0 + cell["scored"] - cell["total"]
    return table


def fits(genre: str, dimension: str, value: str) -> bool:
    """False for a tag that pulls against the genre (see CLASHES)."""
    return value not in CLASHES.get(genre, {}).get(dimension, ())


def _least_tried(table: dict, rng: random.Random) -> dict:
    """The genre tried least, then for each other tag the least-tried value that suits that genre."""
    chosen = {}
    for dimension, values in table.items():            # "genre" comes first in DIMENSIONS
        allowed = {value: cell for value, cell in values.items()
                   if dimension == "genre" or fits(chosen["genre"], dimension, value)}
        fewest = min(cell["made"] for cell in allowed.values())
        chosen[dimension] = rng.choice([value for value, cell in allowed.items() if cell["made"] == fewest])
    return chosen


def _best_record(table: dict, rng: random.Random) -> dict:
    """Thompson sampling: the genre first, then the other tags among those that suit it."""
    chosen = {}
    for dimension, values in table.items():
        allowed = [value for value in values if dimension == "genre" or fits(chosen["genre"], dimension, value)]
        chosen[dimension] = max(allowed, key=lambda value: rng.betavariate(values[value]["alpha"], values[value]["beta"]))
    return chosen


def _describe(attrs: dict) -> str:
    return ", ".join(attrs[dimension] for dimension in DIMENSIONS if dimension in attrs)


def choose(episodes: list[dict], *, explore_share: float, now: float, rng: random.Random | None = None,
           kind: str = "story") -> dict:
    """Decide the next video of a kind: {"mode", "attrs", "parent" (episode to continue or None), "why"}.

    Stories and explainers are judged apart: what works for one says nothing about the other.
    """
    rng = rng or random.Random()
    kept = [episode for episode in episodes if episode["state"] != "discarded" and kind_of(episode) == kind]
    scored = [episode for episode in kept if episode.get("score") is not None]
    table = record(kept, kind)
    if len(scored) < MIN_SCORED:
        attrs = _least_tried(table, rng)
        left = MIN_SCORED - len(scored)
        return {"mode": "explore", "attrs": attrs, "parent": None,
                "why": f"Still learning what works ({left} more scored video{'s' if left != 1 else ''} before the numbers "
                       f"steer anything), so this tries a mix she has not used: {_describe(attrs)}."}
    if rng.random() < explore_share:
        attrs = _least_tried(table, rng)
        return {"mode": "explore", "attrs": attrs, "parent": None,
                "why": f"One in a few videos tries something with little data behind it: {_describe(attrs)}."}
    usual = statistics.median(episode["score"] for episode in scored)
    continued = {episode["parent_id"] for episode in kept if episode.get("parent_id")}
    parts = {}
    for episode in kept:
        if episode.get("series_id"):
            parts[episode["series_id"]] = parts.get(episode["series_id"], 0) + 1
    candidates = [episode for episode in scored
                  if episode["id"] not in continued and episode.get("series_id")
                  and parts.get(episode["series_id"], 0) < MAX_PARTS
                  and now - float(episode.get("scored_at") or 0) <= RECENT_SECONDS
                  and episode["score"] >= max(CONTINUE_SCORE, usual + 0.05)]
    if candidates:
        best = max(candidates, key=lambda episode: episode["score"])
        return {"mode": "continue", "attrs": dict(best.get("attrs") or {}), "parent": best,
                "why": f"“{best['title']}” scored {best['score']:.2f} in its first day against a usual "
                       f"{usual:.2f}, so this is its next part."}
    attrs = _best_record(table, rng)
    return {"mode": "repeat", "attrs": attrs, "parent": None,
            "why": f"A new {KIND_TEXT.get(kind, kind)} built from what has the best record so far: {_describe(attrs)}."}


def summary(episodes: list[dict], kind: str = "story") -> list[dict]:
    """One kind's record as rows for the page, best first within each dimension."""
    rows = []
    for dimension, values in record(episodes, kind).items():
        for value, cell in values.items():
            rows.append({"kind": kind, "dimension": dimension, "label": DIMENSION_TEXT[kind][dimension], "value": value,
                         "made": cell["made"], "scored": cell["scored"], "mean": cell["mean"]})
    order = list(DIMENSIONS)
    return sorted(rows, key=lambda row: (order.index(row["dimension"]), -(row["mean"] if row["mean"] is not None else -1),
                                         -row["made"], row["value"]))
