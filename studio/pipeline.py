"""The order things happen in: read numbers, post what you approved, make the next video.

``Studio.step()`` does one thing and says whether it did anything; the worker calls it
until there is nothing left. Every step saves where it is, so a stop or a crash at any
point resumes without buying a clip twice or posting a video twice.

Money is only spent in ``_film`` (one charge per clip sent to the video service, checked
against the daily budget first). Something only becomes public in ``_post``, and only
for an episode that is in the ``approved`` state.
"""
from __future__ import annotations

from pathlib import Path
import random
import re
import time
import traceback

from studio import assemble, ideas, learn, settings as choices
from studio.model import ModelUnavailable, Writer
from studio.store import StudioStore, day_start, episode_dir, series_dir
from studio.video import FalClient, VideoError, as_data_uri, payload, picture_body
from studio.youtube import NotConnected, UploadLost, YouTube, YouTubeError, connected

POLL_SECONDS = 6.0
CLIP_TIMEOUT = 20 * 60          # a clip still unfinished after this long stops the episode (it can be resumed)
READ_EVERY = 3 * 3600           # seconds between readings of a posted video's numbers
FIRST_READING = 3600
RETRY_READING = 900
REVIEW_BACKLOG = 3              # Rin stops making videos by herself while this many wait for you
_UNSET = object()


class _Wait(Exception):
    """Cannot continue until something outside the studio changes."""

    def __init__(self, stage: str, text: str):
        super().__init__(text)
        self.stage, self.text = stage, text


class _Stop(Exception):
    """The worker was asked to stop; the episode stays where it is and resumes later."""


def next_kind(store, settings: dict) -> str:
    """The kind of video to make now: the chosen one, or with "both" whichever there are fewer of."""
    if settings["kind"] != "both":
        return settings["kind"]
    return "story" if store.made_of("story") <= store.made_of("explainer") else "explainer"


class Studio:
    def __init__(self, root, *, store=None, ask=None, video=_UNSET, channel=_UNSET, speak=_UNSET, tools=_UNSET,
                 clock=time.time, sleep=time.sleep, rng=None, stopping=lambda: False):
        self.root = Path(root).resolve()
        self.clock, self.sleep, self.stopping = clock, sleep, stopping
        self.store = store or StudioStore(self.root, clock=clock)
        self.rng = rng or random.Random()
        self.ask = ask
        self._video_given, self._channel_given, self._speak_given, self._tools_given = video, channel, speak, tools

    # ---- what the outside world provides ----------------------------------------------

    def _video(self):
        if self._video_given is not _UNSET:
            return self._video_given
        key = choices.secrets(self.root)["fal_key"]
        return FalClient(key) if key else None

    def _channel(self):
        if self._channel_given is not _UNSET:
            return self._channel_given
        found = choices.secrets(self.root)
        if not (found["youtube_client_id"] and found["youtube_client_secret"] and connected(self.root)):
            return None
        return YouTube(self.root, found["youtube_client_id"], found["youtube_client_secret"])

    def _speak(self):
        return assemble.azure_voice(choices.secrets(self.root)) if self._speak_given is _UNSET else self._speak_given

    def _tools(self):
        return choices.find_ffmpeg() if self._tools_given is _UNSET else self._tools_given

    # ---- money ------------------------------------------------------------------------

    def spent_today(self) -> float:
        return self.store.spent(since=day_start(self.clock()))

    def _affordable(self, clips: int, settings: dict) -> bool:
        each = choices.shot_cost(settings) + choices.still_cost(settings)
        return self.spent_today() + clips * each <= settings["daily_budget_usd"] + 1e-9

    def _unfilmed(self, episode: dict, settings: dict) -> int:
        shots = self.store.shots(episode["id"])
        return sum(shot["state"] in ("pending", "failed") for shot in shots) if shots else settings["shots"]

    # ---- deciding what is due ---------------------------------------------------------

    def _cleared(self, episode: dict, settings: dict) -> bool:
        stage = episode["stage"]
        if stage == "video_key":
            return self._video() is not None
        if stage == "ffmpeg":
            return self._tools() is not None
        if stage == "youtube":
            return self._channel() is not None
        if stage == "budget":
            return self._affordable(self._unfilmed(episode, settings), settings)
        return False

    def _reading_due(self, post: dict, readings: list[dict]) -> bool:
        if not post.get("posted_at"):
            return False
        now = self.clock()
        age = now - post["posted_at"]
        if age < FIRST_READING:
            return False
        if not readings:
            return True
        if age >= learn.SCORE_AFTER_HOURS * 3600 and readings[-1]["hours"] < learn.SCORE_AFTER_HOURS:
            return True
        return now - max(row["at"] for row in readings) >= READ_EVERY

    def _wants_own_video(self, settings: dict) -> bool:
        if not settings["auto"] or self._video() is None or self._tools() is None:
            return False
        counts = self.store.counts()
        return (counts["works"] == 0 and counts["by_state"].get("review", 0) < REVIEW_BACKLOG
                and self.store.started_since(day_start(self.clock()), requested_by="rin") < settings["videos_per_day"]
                and self._affordable(settings["shots"], settings))

    def has_work(self) -> bool:
        """True when a worker started now would do something. Reads only local files."""
        settings = choices.load(self.root)
        if self.store.counts()["works"]:
            return True
        if any(self._cleared(episode, settings) for episode in self.store.list(("waiting",))):
            return True
        if self._channel() is not None and self.clock() >= float(self.store.meta("read_retry_at") or 0):
            if any(self._reading_due(post, self.store.metrics(post["id"]))
                   for post in self.store.posts(state="live", open_only=True)):
                return True
        return self._wants_own_video(settings)

    # ---- one step ---------------------------------------------------------------------

    def step(self) -> bool:
        for action in (self._read_numbers, self._resume_waiting, self._post_next, self._produce_next, self._start_own):
            if self.stopping():
                return False
            if action():
                return True
        return False

    def _guard(self, episode: dict, work) -> bool:
        """Run one episode step; turn what goes wrong into a state the page can explain."""
        episode_id, entered = episode["id"], episode["state"]
        try:
            work(episode)
        except _Stop:
            return False
        except _Wait as wait:
            self.store.move(episode_id, "waiting", wait.text, stage=wait.stage, resume=entered)
        except NotConnected as error:
            self.store.move(episode_id, "waiting", str(error), stage="youtube", resume=entered)
        except (VideoError, assemble.EditError, YouTubeError, ModelUnavailable, ValueError) as error:
            self.store.move(episode_id, "failed", str(error), resume=entered)
        except Exception as error:  # noqa: BLE001 - one episode must never take the worker down
            traceback.print_exc()
            self.store.move(episode_id, "failed", f"Something unexpected went wrong ({type(error).__name__}). "
                                                  "The details are in .rin/logs/studio-worker.out.", resume=entered)
        return True

    def _resume_waiting(self) -> bool:
        settings, moved = choices.load(self.root), False
        for episode in self.store.list(("waiting",)):
            if self._cleared(episode, settings):
                self.store.move(episode["id"], episode["resume"] or "queued", "Continuing.")
                moved = True
        return moved

    def _produce_next(self) -> bool:
        episode = self.store.oldest(("queued", "writing", "filming", "editing"))
        if episode is None:
            return False
        work = {"queued": self._write, "writing": self._write, "filming": self._film, "editing": self._edit}[episode["state"]]
        return self._guard(episode, work)

    def _post_next(self) -> bool:
        episode = self.store.oldest(("approved", "posting"))
        return self._guard(episode, self._post) if episode else False

    def _start_own(self) -> bool:
        if not self._wants_own_video(choices.load(self.root)):
            return False
        settings = choices.load(self.root)
        self.store.request(requested_by="rin", kind=next_kind(self.store, settings))
        return True

    # ---- writing ----------------------------------------------------------------------

    def _write(self, episode: dict) -> None:
        store, episode_id, settings = self.store, episode["id"], choices.load(self.root)
        kind = episode.get("kind") or "story"
        explainer = kind == "explainer"
        word = "script" if explainer else "story"
        store.move(episode_id, "writing", f"Rin is writing the {word}.", stage=f"Writing the {word}", note="")
        others = [other for other in store.list(limit=1000) if other["id"] != episode_id]
        if episode["premise"]:
            choice = {"mode": "premise", "attrs": {}, "parent": None,
                      "why": "You gave the topic." if explainer else "You gave the premise."}
        else:
            choice = learn.choose(others, explore_share=settings["explore_share"], now=self.clock(), rng=self.rng,
                                  kind=kind)
        parent = choice["parent"]
        series = store.series(parent["series_id"]) if parent else None
        earlier = [part for part in store.series_episodes(series["id"])
                   if part["id"] != episode_id and (part.get("plan") or {}).get("shots")] if series else []
        comments = [text for post in store.posts(episode_id=parent["id"]) for text in post["comments"]] if parent else []
        writer = self.ask or Writer(self.root, settings["writer"], key=choices.secrets(self.root)["openai_key"],
                                    note=lambda text: store.note(episode_id, text))
        if explainer and isinstance(writer, Writer):
            writer.research = True           # a cloud writer looks the facts up before it writes
        plan = ideas.write(self.root, choice=choice, settings=settings, premise=episode["premise"],
                           series=series if earlier else None, earlier=earlier, comments=comments,
                           recent=ideas.recent_stories(others, kind), ask=writer, kind=kind)
        if explainer:
            plan["sources"] = list(getattr(writer, "sources", []))[:6]
        if getattr(writer, "cost", 0) > 0:
            store.charge(episode_id, -1, round(writer.cost, 4), f"{word}: {writer.used}")
        if series and earlier:
            series_id, number = series["id"], max(part["number"] for part in earlier) + 1
            bible = dict(series["bible"])            # what this part adds joins the series, under its own name
            for key in ("characters", "places"):
                known = {item["name"].lower() for item in bible.get(key) or []}
                bible[key] = list(bible.get(key) or []) + [item for item in plan[key] if item["name"].lower() not in known]
            store.update_series(series_id, bible=bible)
        else:
            series_id = store.create_series(
                plan["series_title"],
                {"style": plan["style"], "characters": plan["characters"], "places": plan["places"]}, plan["attrs"])
            number = 1
        store.update(episode_id, series_id=series_id, number=number, parent_id=parent["id"] if parent else None,
                     mode=choice["mode"], why=choice["why"], attrs=plan["attrs"], title=ideas.video_title(plan, number),
                     plan=plan)
        store.save_shots(episode_id, [{"prompt": ideas.shot_prompt(plan, shot), "narration": shot["narration"]}
                                      for shot in plan["shots"]])
        store.move(episode_id, "filming", f"The {word} is written. Filming is next.", stage="Filming",
                   note=f"{word.capitalize()} written{' by ' + writer.used if getattr(writer, 'used', '') else ''}: "
                        f"“{plan['title']}”. {choice['why']}"
                        + (f" {len(plan['sources'])} source{'s' if len(plan['sources']) != 1 else ''} looked up."
                           if explainer and plan["sources"] else ""))

    # ---- filming (the step that costs money) ------------------------------------------

    def _film(self, episode: dict) -> None:
        store, episode_id, settings = self.store, episode["id"], choices.load(self.root)
        client = self._video()
        if client is None:
            raise _Wait("video_key", "The story is written. Filming needs a fal.ai key: add FAL_KEY to .env "
                                     "and Rin continues by herself.")
        shots = store.shots(episode_id)
        if not shots:
            raise ValueError("This story has no shots to film. Discard it and ask for another.")
        unsent = [shot for shot in shots if shot["state"] in ("pending", "failed")]
        cost = choices.shot_cost(settings)
        needed = len(unsent) * (cost + choices.still_cost(settings))     # with each clip's opening frame, when on
        if unsent and not self._affordable(len(unsent), settings):
            raise _Wait("budget", f"Today's budget of ${settings['daily_budget_usd']:.2f} would be passed "
                                  f"(${self.spent_today():.2f} spent, ${needed:.2f} needed). "
                                  "Filming continues tomorrow, or sooner if you raise the budget.")
        # The account's real balance, when the key is allowed to read it: no clip is sent that it cannot pay for.
        read_balance = getattr(client, "balance", None)
        before = read_balance() if read_balance and unsent else None
        if before is not None:
            store.set_meta("fal_balance", f"{before:.4f}")
            if before + 1e-9 < needed:
                raise _Wait("balance", f"fal.ai has ${before:.2f} of credit left and this video needs about "
                                       f"${needed:.2f} to film. Top up at fal.ai, then press Check again.")
        store.update(episode_id, state="filming", stage="Filming", detail=f"Filming {len(shots)} clips.")
        stills = {}
        if unsent and choices.keeps_characters(settings) and hasattr(client, "picture"):
            stills = self._draw(episode, unsent, settings, client)
        from_picture = choices.image_to_video(settings["model"])
        for shot in unsent:
            still = stills.get(shot["idx"], "")
            ticket = client.submit(from_picture if still else settings["model"],
                                   payload(settings["model"], shot["prompt"], settings, image_url=still))
            store.update_shot(episode_id, shot["idx"], state="sent", request={**ticket, "still_url": still},
                              sent_at=self.clock(), error="")
            store.charge(episode_id, shot["idx"], cost, settings["model"])
        if unsent:
            store.note(episode_id, f"Sent {len(unsent)} clip{'s' if len(unsent) != 1 else ''} to {settings['model']} "
                                   f"(about ${len(unsent) * cost:.2f})"
                                   + (f", {len(stills)} of them starting from a picture drawn from the reference pictures."
                                      if stills else "."))
        folder = episode_dir(self.root, episode_id)
        began = self.clock()                 # "Try again" gives slow clips a fresh wait
        while True:
            shots = store.shots(episode_id)
            for shot in (shot for shot in shots if shot["state"] == "sent"):
                try:
                    url = client.collect(shot["request"])
                    if url:
                        target = folder / f"shot_{shot['idx']}.mp4"
                        client.download(url, target)
                        store.update_shot(episode_id, shot["idx"], state="done", file=str(target))
                except VideoError as error:
                    store.update_shot(episode_id, shot["idx"], state="failed", error=str(error))
                    store.refund(episode_id, shot["idx"])
            shots = store.shots(episode_id)
            waiting = [shot for shot in shots if shot["state"] == "sent"]
            ready = sum(shot["state"] == "done" for shot in shots)
            store.update(episode_id, detail=f"Filming: {ready} of {len(shots)} clips ready.")
            if not waiting:
                break
            if self.stopping():
                raise _Stop()
            if any(self.clock() - max(began, float(shot["sent_at"] or 0)) > CLIP_TIMEOUT for shot in waiting):
                raise VideoError(f"fal.ai has not finished {len(waiting)} clip{'s' if len(waiting) != 1 else ''} after "
                                 f"{CLIP_TIMEOUT // 60} minutes. Try again collects them without paying twice.")
            self.sleep(POLL_SECONDS)
        failed = [shot for shot in shots if shot["state"] == "failed"]
        if failed:
            raise VideoError(f"{len(failed)} of {len(shots)} clips could not be made ({failed[0]['error']}) "
                             "Try again re-films only those; they were not charged to the budget.")
        after = read_balance() if before is not None else None
        if after is not None:
            store.set_meta("fal_balance", f"{after:.4f}")
            if before - after > 0.004:
                store.note(episode_id, f"fal.ai's balance went from ${before:.2f} to ${after:.2f}: these clips cost "
                                       f"${before - after:.2f} (the estimate was ${needed:.2f}).")
        store.move(episode_id, "editing", "All clips are ready. Editing is next.", stage="Editing")

    def _draw(self, episode: dict, unsent: list[dict], settings: dict, client) -> dict[int, str]:
        """Opening frames for the clips about to be filmed, drawn from one reference picture per character.

        The reference pictures belong to the series, so later parts show the same people. Returns
        {shot index: picture address}. A clip whose frame cannot be drawn is simply left out and is
        filmed from the written description, as every clip was before this existed.
        """
        store, episode_id, plan = self.store, episode["id"], episode["plan"]
        series = store.series(episode.get("series_id"))
        if not series:
            return {}
        bible = dict(series["bible"])

        def pictures(key: str, items: list[dict], prompt_of, prefix: str, doing: str) -> dict[str, str]:
            """{name: address} of the saved reference picture of each item, drawing the ones not drawn yet."""
            saved_all, found = dict(bible.get(key) or {}), {}
            for item in items[:ideas.MAX_CAST]:
                name, saved = item["name"], saved_all.get(item["name"]) or {}
                if saved.get("url") and client.reachable(saved["url"]):
                    found[name] = saved["url"]
                    continue
                if saved.get("file") and Path(saved["file"]).is_file():
                    found[name] = as_data_uri(saved["file"])             # the same picture the earlier parts used
                    continue
                store.update(episode_id, detail=doing.format(name=name))
                url = client.picture(choices.PORTRAIT_MODEL, picture_body(prompt_of(plan, item)))
                store.charge(episode_id, -2, choices.PICTURE_USD, f"picture of {name}")
                target = series_dir(self.root, series["id"]) / (
                    prefix + (re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "item") + (Path(url.split("?")[0]).suffix or ".png"))
                try:
                    client.download(url, target)
                except VideoError:
                    target = None
                saved_all[name] = {"url": url, "file": str(target) if target else ""}
                bible[key] = saved_all
                store.update_series(series["id"], bible=bible)
                found[name] = url
            return found

        try:
            references = pictures("portraits", plan.get("characters") or [], ideas.portrait_prompt, "",
                                  "Drawing {name}, so every clip shows the same one.")
            settings_of = pictures("place_pictures", plan.get("places") or [], ideas.place_prompt, "place_",
                                   "Drawing {name}, so every clip is set in the same place.")
        except VideoError as error:
            store.note(episode_id, f"The reference pictures could not be drawn ({error}), so these clips "
                                   "are filmed from the written description.")
            return {}
        stills, missed = {}, []
        for shot in unsent:
            if self.stopping():
                raise _Stop()
            index = shot["idx"]
            kept = (shot.get("request") or {}).get("still_url")
            if kept and client.reachable(kept):
                stills[index] = kept                                    # drawn before a restart or a "Try again"
                continue
            scene = plan["shots"][index]
            people = [person for person in ideas.people_in(plan, scene) if person["name"] in references]
            place = ideas.place_of(plan, scene)
            place = place if place and place["name"] in settings_of else None
            if not people and not place:
                continue                                                # nothing to keep the same in this shot
            store.update(episode_id, detail=f"Drawing the opening frame of clip {index + 1} of {len(plan['shots'])}.")
            try:
                url = client.picture(choices.STILL_MODEL, picture_body(
                    ideas.still_prompt(plan, scene, people, place),
                    [references[person["name"]] for person in people] + ([settings_of[place["name"]]] if place else [])))
            except VideoError as error:
                missed.append(str(error))
                continue
            store.charge(episode_id, index, choices.PICTURE_USD, "opening frame")
            store.update_shot(episode_id, index, request={"still_url": url})
            stills[index] = url
            try:
                client.download(url, episode_dir(self.root, episode_id) / f"still_{index}{Path(url.split('?')[0]).suffix or '.png'}")
            except VideoError:
                pass                                                    # the saved copy is only for you to look at
        if missed:
            store.note(episode_id, f"{len(missed)} opening frame{'s' if len(missed) != 1 else ''} could not be drawn "
                                   f"({missed[0]}), so {'those clips are' if len(missed) != 1 else 'that clip is'} "
                                   "filmed from the written description.")
        return stills

    # ---- editing ----------------------------------------------------------------------

    def _edit(self, episode: dict) -> None:
        store, episode_id, settings = self.store, episode["id"], choices.load(self.root)
        tools = self._tools()
        if tools is None:
            raise _Wait("ffmpeg", "The clips are ready. Editing needs ffmpeg and ffprobe on this computer's PATH.")
        shots = store.shots(episode_id)
        missing = [shot for shot in shots if not (shot["file"] and Path(shot["file"]).is_file())]
        if missing or not shots:
            for shot in missing:
                store.update_shot(episode_id, shot["idx"], state="pending", file="")
            store.move(episode_id, "filming", f"{len(missing)} clip file{'s are' if len(missing) != 1 else ' is'} "
                                              "missing from disk, so they are being filmed again.", stage="Filming")
            return
        store.update(episode_id, state="editing", stage="Editing", detail="Recording narration and editing the video.")
        folder = episode_dir(self.root, episode_id)
        speak = self._speak() if settings["narration"] else None
        final = folder / "final.mp4"
        result = assemble.build(folder, [{"file": shot["file"], "narration": shot["narration"]} for shot in shots],
                                episode["plan"], final, tools=tools, speak=speak,
                                note=lambda text: store.note(episode_id, text))
        store.update(episode_id, video=str(final), seconds=result["seconds"])
        if settings["narration"] and not result["narrated"]:
            store.note(episode_id, "Rin's voice was not available, so this video has captions without narration.")
        length = f"{result['seconds']:.0f} seconds"
        if settings["ask_before_posting"]:
            store.move(episode_id, "review", f"Finished ({length}). Watch it, then post it or discard it.")
        else:
            store.move(episode_id, "approved", f"Finished ({length}). Posting is next.")

    # ---- posting (the step that makes something public) -------------------------------

    def _post(self, episode: dict) -> None:
        store, episode_id, settings = self.store, episode["id"], choices.load(self.root)
        channel = self._channel()
        if channel is None:
            raise _Wait("youtube", "Ready to post. Connect Rin's YouTube channel on the Studio page and she posts it.")
        path = Path(episode["video"] or "")
        if not path.is_file():
            raise ValueError("The finished video file is missing from disk, so it cannot be posted.")
        post_id = store.add_post(episode_id, "youtube")
        post = next(row for row in store.posts(episode_id=episode_id) if row["id"] == post_id)
        if post["state"] != "live":
            store.update(episode_id, state="posting", stage="Uploading", detail="Uploading to YouTube.")
            title, video_id = episode["title"], ""
            if post["session"]:
                try:
                    video_id = channel.finish_upload(post["session"], path, resumed=True)
                except UploadLost:
                    video_id = channel.find_upload(title)      # it may have finished just before the interruption
                    store.update_post(post_id, session="")
            if not video_id:
                session = channel.start_upload(path, title=title, description=ideas.description(episode["plan"]),
                                               tags=episode["plan"].get("hashtags", []), privacy=settings["privacy"])
                store.update_post(post_id, session=session, privacy=settings["privacy"])
                video_id = channel.finish_upload(session, path)
            store.update_post(post_id, state="live", remote_id=video_id, session="", posted_at=self.clock(),
                              url=f"https://www.youtube.com/shorts/{video_id}",
                              privacy=post["privacy"] or settings["privacy"])
        privacy = next(row for row in store.posts(episode_id=episode_id) if row["id"] == post_id)["privacy"]
        store.move(episode_id, "posted", f"Posted to YouTube ({privacy}). Its first-day numbers arrive over the next 24 hours.")

    # ---- reading the numbers ----------------------------------------------------------

    def _read_numbers(self) -> bool:
        store = self.store
        channel = self._channel()
        if channel is None or self.clock() < float(store.meta("read_retry_at") or 0):
            return False
        did = False
        for post in store.posts(state="live", open_only=True):
            if not self._reading_due(post, store.metrics(post["id"])):
                continue
            try:
                self._read(post, channel)
            except Exception as error:  # noqa: BLE001 - offline, signed out or rate-limited: try again later
                print(f"[STUDIO] numbers not read ({type(error).__name__}: {error})", flush=True)
                store.set_meta("read_retry_at", self.clock() + RETRY_READING)
                return did
            did = True
        return did

    def _read(self, post: dict, channel) -> None:
        store, episode_id = self.store, post["episode_id"]
        hours = (self.clock() - post["posted_at"]) / 3600.0
        numbers = channel.numbers(post["remote_id"])
        if numbers is None:
            store.update_post(post["id"], done=1, detail="No longer on YouTube.")
            store.note(episode_id, "This video is no longer on YouTube, so Rin stopped reading its numbers.")
            return
        if numbers["upload"] in ("rejected", "failed"):
            why = f"YouTube {numbers['upload']} this video" + (f" ({numbers['reason']})." if numbers["reason"] else ".")
            store.update_post(post["id"], done=1, state="failed", detail=why)
            store.move(episode_id, "failed", why + " It is not counted in what Rin learns.")
            return
        try:
            watched = channel.watched(post["remote_id"], post["posted_at"])
        except YouTubeError:
            watched = {}
        store.add_metrics(post["id"], hours=hours, views=numbers["views"], likes=numbers["likes"],
                          comments=numbers["comments"], watched_pct=watched.get("watched_pct"),
                          watched_seconds=watched.get("watched_seconds"))
        day = learn.first_day(store.metrics(post["id"]))
        if day is not None:
            try:
                store.update_post(post["id"], comments=ideas.clean_comments(channel.comments(post["remote_id"])))
            except YouTubeError:
                pass
            others = [learn.first_day(store.metrics(other["id"])) for other in store.posts()
                      if other["platform"] == post["platform"] and other["id"] != post["id"]]
            others = [other for other in others if other]
            usual = learn.usual_views(others) if others else max(1.0, day["views"])
            value = learn.score(day, usual)
            store.update_post(post["id"], score=value)
            episode = store.get(episode_id)
            text = (f"First day: {day['views']:.0f} views, {day['likes']:.0f} likes, {day['comments']:.0f} comments"
                    + (f", {day['watched_pct']:.0f}% watched on average" if day["watched_pct"] is not None else "")
                    + f". Score {value:.2f} (her usual first day is {usual:.0f} views)."
                    + (" Read late, so this covers more than one day." if day["late"] else ""))
            first_time = episode["score"] is None
            store.update(episode_id, score=value, scored_at=episode["scored_at"] or self.clock(), state="scored",
                         detail=text, stage="")
            if first_time:
                store.note(episode_id, text)
        if hours >= learn.STOP_AFTER_HOURS:
            store.update_post(post["id"], done=1)


def has_work(root) -> bool:
    return Studio(root).has_work()
