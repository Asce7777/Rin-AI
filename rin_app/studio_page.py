"""The Studio page: ask Rin for a video, watch it, post it, and see what she has learned.

One list per question you actually have:
    In the works   what Rin is writing, filming, editing or uploading right now
    Needs you      finished videos to watch and approve, and anything that stopped, with its one fix
    Posted         what is live, with its first-day numbers and score
    Learned        which kinds of story have done well so far, and how sure she is
"""
from __future__ import annotations

import json

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLineEdit, QMessageBox, QScrollArea,
    QSpinBox, QSplitter, QStackedWidget, QVBoxLayout, QWidget,
)

from studio.store import IN_WORKS, LIVE, NEEDS_YOU
from .jobs_page import _clear, _item, _table
from .ui import ago, button, label, panel, set_tone

TABS = (("works", "In the works", IN_WORKS), ("needs", "Needs you", NEEDS_YOU), ("posted", "Posted", LIVE),
        ("learned", "What she has learned", ()))
STATE_TEXT = {
    "queued": "Waiting to start", "writing": "Writing the story", "filming": "Filming", "editing": "Editing",
    "review": "Ready to watch", "approved": "Approved, posting next", "posting": "Uploading", "posted": "Live",
    "scored": "Live, scored", "waiting": "Waiting on something", "failed": "Stopped", "discarded": "Discarded",
}
STATE_TONE = {"writing": "mint", "filming": "mint", "editing": "mint", "posting": "mint", "posted": "mint",
              "scored": "mint", "review": "gold", "approved": "gold", "waiting": "gold", "failed": "error"}
MODE_TEXT = {"continue": "Next part of a story that did well", "repeat": "New story from what has worked",
             "explore": "Trying something new", "premise": "Your premise"}
PRIVACY = (("Public", "public"), ("Unlisted", "unlisted"), ("Private", "private"))
KINDS = (("Stories", "story"), ("Tech explainers", "explainer"), ("Both, in turn", "both"))
PREMISE_HINT = {"story": "A premise for the next story (optional). Leave it empty and Rin decides.",
                "explainer": "A topic to explain, such as how USB-C cables differ (optional). Leave it empty and Rin picks one.",
                "both": "A premise or topic for the next video (optional). Leave it empty and Rin decides."}
EMPTY = {"works": "Nothing in the works. Ask for a video above, or let Rin make them on her own.",
         "needs": "Nothing needs you. Finished videos appear here for you to watch before they are posted.",
         "posted": "Nothing posted yet. A video shows up here once you approve it and it is live."}


def _number(value) -> str:
    return f"{int(value):,}" if isinstance(value, (int, float)) else "—"


class StudioPage(QWidget):
    def __init__(self, studio, parent=None):
        super().__init__(parent)
        self.studio = studio
        self._tab = "needs"
        self._snapshot: dict = {}
        self._rows: list[dict] = []
        self._selected = None
        self._signature = self._detail_signature = None
        self._populating = False
        self._notice = None                  # (tone, text) from the last action, shown until the next one
        self._build()
        studio.changed.connect(self.render)
        studio.notice.connect(self._on_notice)
        self.render(studio.snapshot())

    # ---- layout -----------------------------------------------------------------------

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(13)

        self.banner = QFrame()
        self.banner.setObjectName("JobsBanner")
        row = QHBoxLayout(self.banner)
        row.setContentsMargins(14, 10, 10, 10)
        self.banner_text = label("", wrap=True)
        row.addWidget(self.banner_text, 1)
        self.banner_action = button("", lambda: None, "AskButton")
        row.addWidget(self.banner_action)
        self._banner_callback = None
        self.banner_action.clicked.connect(lambda: self._banner_callback and self._banner_callback())
        layout.addWidget(self.banner)

        top, top_layout = panel()
        top_layout.setContentsMargins(18, 16, 18, 16)
        top_layout.setSpacing(11)
        ask = QHBoxLayout()
        ask.setSpacing(11)
        self.kind = QComboBox()
        self.kind.setObjectName("CompactCombo")
        self.kind.setAccessibleName("What Rin makes")
        self.kind.setToolTip("Stories are short original fiction. Tech explainers teach one idea about how a technology "
                             "works or is made, and list their facts for you to check before posting.")
        for text_, value in KINDS:
            self.kind.addItem(text_, value)
        self.kind.currentIndexChanged.connect(lambda *_: self._save(kind=self.kind.currentData()))
        ask.addWidget(self.kind)
        self.premise = QLineEdit()
        self.premise.setPlaceholderText("A premise for the next video (optional). Leave it empty and Rin decides.")
        self.premise.setAccessibleName("Premise for the next video")
        self.premise.setMaxLength(600)
        self.premise.returnPressed.connect(self._make)
        ask.addWidget(self.premise, 1)
        self.make_button = button("Make a video", self._make, "PrimaryButton")
        ask.addWidget(self.make_button)
        top_layout.addLayout(ask)
        self.money = label("", "Small", True)
        top_layout.addWidget(self.money)

        options = QHBoxLayout()
        options.setSpacing(10)
        self.auto_box = QCheckBox("Rin makes videos on her own, up to")
        self.auto_box.toggled.connect(self._toggle_auto)
        options.addWidget(self.auto_box)
        self.per_day = QSpinBox()
        self.per_day.setRange(1, 6)
        self.per_day.setFixedWidth(92)
        self.per_day.setAccessibleName("Videos Rin may start each day")
        self.per_day.valueChanged.connect(lambda value: self._save(videos_per_day=value))
        options.addWidget(self.per_day)
        options.addWidget(label("a day", "Muted"))
        options.addSpacing(14)
        options.addWidget(label("Daily budget $", "Muted"))
        self.budget = QDoubleSpinBox()
        self.budget.setFixedWidth(120)
        self.budget.setRange(0, 200)
        self.budget.setDecimals(2)
        self.budget.setSingleStep(1.0)
        self.budget.setAccessibleName("Daily budget in dollars")
        self.budget.setKeyboardTracking(False)
        self.budget.valueChanged.connect(lambda value: self._save(daily_budget_usd=value))
        options.addWidget(self.budget)
        options.addSpacing(14)
        options.addWidget(label("Story writer", "Muted"))
        self.writer = QComboBox()
        self.writer.setObjectName("CompactCombo")
        self.writer.setToolTip("Who writes each story. A cloud model writes better stories for a few cents each, using "
                               "the OpenAI key Rin already has; if it cannot be reached, her local model writes instead.")
        self.writer.currentIndexChanged.connect(lambda *_: self._save(writer=self.writer.currentData()))
        options.addWidget(self.writer)
        options.addStretch()
        top_layout.addLayout(options)

        # How long a story is: yours to set. Rin never changes these, including when she works on her own.
        length = QHBoxLayout()
        length.setSpacing(10)
        length.addWidget(label("Story length:", "Muted"))
        self.clips = QSpinBox()
        self.clips.setRange(2, 12)
        self.clips.setFixedWidth(92)
        self.clips.setAccessibleName("Clips per video")
        self.clips.setToolTip("How many scenes a story gets. More clips give the story more room and cost more to film.")
        self.clips.valueChanged.connect(lambda value: self._save(shots=value))
        length.addWidget(self.clips)
        length.addWidget(label("clips of", "Muted"))
        self.clip_seconds = QComboBox()
        self.clip_seconds.setObjectName("CompactCombo")
        self.clip_seconds.setAccessibleName("Seconds per clip")
        self.clip_seconds.setToolTip("How long each scene runs, and so how many words Rin can say over it. "
                                     "The choices are the lengths the video model can make.")
        self.clip_seconds.currentIndexChanged.connect(
            lambda *_: self.clip_seconds.currentData() and self._save(shot_seconds=self.clip_seconds.currentData()))
        length.addWidget(self.clip_seconds)
        length.addSpacing(8)
        self.same_box = QCheckBox("Same characters and places in every clip")
        self.same_box.setToolTip("Rin first draws one reference picture of each character and each place, then draws every "
                                 "clip's opening frame from those pictures, so people and settings stay the same from clip "
                                 "to clip and from part to part. Adds about 8 cents a clip and about half a minute of "
                                 "drawing each.")
        self.same_box.toggled.connect(lambda checked: self._save(same_characters=checked))
        length.addWidget(self.same_box)
        self.length_note = label("", "Small")
        length.addSpacing(8)
        length.addWidget(self.length_note, 1)
        top_layout.addLayout(length)

        posting = QHBoxLayout()
        posting.setSpacing(10)
        self.ask_box = QCheckBox("Ask me before posting")
        self.ask_box.toggled.connect(self._toggle_ask)
        posting.addWidget(self.ask_box)
        posting.addSpacing(14)
        posting.addWidget(label("Posts are", "Muted"))
        self.privacy = QComboBox()
        self.privacy.setObjectName("CompactCombo")
        for text, value in PRIVACY:
            self.privacy.addItem(text, value)
        self.privacy.currentIndexChanged.connect(lambda *_: self._save(privacy=self.privacy.currentData()))
        posting.addWidget(self.privacy)
        posting.addSpacing(14)
        posting.addWidget(label("Video model", "Muted"))
        self.model = QComboBox()
        self.model.setObjectName("CompactCombo")
        self.model.currentIndexChanged.connect(lambda *_: self._save(model=self.model.currentData()))
        posting.addWidget(self.model)
        posting.addStretch()
        self.channel = label("", "Small")
        posting.addWidget(self.channel)
        self.connect_button = button("Connect YouTube", self._connect, "AskButton")
        posting.addWidget(self.connect_button)
        top_layout.addLayout(posting)
        layout.addWidget(top)

        tabs = QHBoxLayout()
        tabs.setSpacing(8)
        self.tab_group = QButtonGroup(self)
        self.tab_group.setExclusive(True)
        self.tab_buttons = {}
        for name, text, _states in TABS:
            tab = button(text, lambda _checked=False, name=name: self.set_tab(name), "FilterButton")
            tab.setCheckable(True)
            self.tab_group.addButton(tab)
            self.tab_buttons[name] = tab
            tabs.addWidget(tab)
        tabs.addStretch()
        self.working = label("", "Small")
        tabs.addWidget(self.working)
        layout.addLayout(tabs)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._list_page())
        self.stack.addWidget(self._learned_page())
        layout.addWidget(self.stack, 1)
        self.set_tab(self._tab)

    def _list_page(self) -> QWidget:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        left, left_layout = panel()
        left_layout.setContentsMargins(14, 14, 14, 14)
        self.table = _table(["VIDEO", "STATUS", "SCORE", "UPDATED"], 0, {1: 190, 2: 70, 3: 104})
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.itemSelectionChanged.connect(self._row_selected)
        self.table.cellDoubleClicked.connect(lambda row, _column: self._watch(self._rows[row]))
        left_layout.addWidget(self.table, 1)
        self.empty = label("", "Muted", True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(self.empty)
        splitter.addWidget(left)
        right, right_layout = panel()
        right_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("DetailBody")
        self.detail = QVBoxLayout(body)
        self.detail.setContentsMargins(22, 20, 22, 20)
        self.detail.setSpacing(10)
        scroll.setWidget(body)
        right_layout.addWidget(scroll)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([640, 450])
        return splitter

    def _learned_page(self) -> QWidget:
        frame, layout = panel()
        layout.setContentsMargins(18, 16, 18, 16)
        self.learned_note = label("", "Muted", True)
        layout.addWidget(self.learned_note)
        self.learned = _table(["WHAT", "CHOICE", "VIDEOS MADE", "WITH A SCORE", "AVERAGE SCORE"], 1, {0: 170, 2: 120, 3: 120, 4: 130})
        self.learned.verticalHeader().setDefaultSectionSize(30)
        layout.addWidget(self.learned, 1)
        return frame

    # ---- tabs and banner --------------------------------------------------------------

    def set_tab(self, name: str):
        self._tab = name
        self.tab_buttons[name].setChecked(True)
        self.stack.setCurrentIndex(1 if name == "learned" else 0)
        self._signature = None
        self._fill()

    def _on_notice(self, tone: str, message: str):
        self._notice = ({"good": "mint", "warn": "gold"}.get(tone, "neutral"), message)
        self._render_banner()

    def _render_banner(self):
        problems = self._snapshot.get("setup") or []
        self._banner_callback = None
        if self._snapshot.get("error"):
            tone, text = "error", self._snapshot["error"]
        elif self._notice:
            tone, text = self._notice
        elif problems:
            tone, text = "gold", problems[0]["text"] + (f"  ({len(problems) - 1} more after this.)" if len(problems) > 1 else "")
            if problems[0]["key"] == "youtube":
                self._banner_callback, action = self._connect, "Connect YouTube"
            else:
                self._banner_callback, action = self._check_again, "Check again"
            self.banner_action.setText(action)
        else:
            self.banner.hide()
            return
        self.banner_text.setText(text)
        self.banner_action.setVisible(self._banner_callback is not None)
        set_tone(self.banner, tone)
        self.banner.show()

    def _check_again(self):
        self._notice = None
        self.studio.refresh()

    # ---- rendering --------------------------------------------------------------------

    def render(self, snapshot: dict):
        if not snapshot:
            self._render_banner()
            return
        if "error" in snapshot:
            self._snapshot = {**self._snapshot, "error": snapshot["error"]}
            self._render_banner()
            return
        self._snapshot = snapshot
        chosen, counts = snapshot["settings"], snapshot["counts"]
        self._populating = True
        try:
            self.auto_box.setChecked(chosen["auto"])
            self.kind.setCurrentIndex(max(0, self.kind.findData(chosen["kind"])))
            self.premise.setPlaceholderText(PREMISE_HINT.get(chosen["kind"], PREMISE_HINT["story"]))
            self.per_day.setValue(chosen["videos_per_day"])
            self.clips.setValue(chosen["shots"])
            self.same_box.setChecked(chosen["same_characters"])
            self.same_box.setEnabled(bool(snapshot.get("can_keep_characters", True)))
            lengths = snapshot.get("clip_seconds") or [chosen["shot_seconds"]]
            if [self.clip_seconds.itemData(index) for index in range(self.clip_seconds.count())] != lengths:
                self.clip_seconds.clear()
                for seconds in lengths:
                    self.clip_seconds.addItem(f"{seconds} seconds", seconds)
            self.clip_seconds.setCurrentIndex(max(0, self.clip_seconds.findData(chosen["shot_seconds"])))
            if not self.budget.hasFocus():
                self.budget.setValue(chosen["daily_budget_usd"])
            self.ask_box.setChecked(chosen["ask_before_posting"])
            self.privacy.setCurrentIndex(max(0, self.privacy.findData(chosen["privacy"])))
            if self.model.count() != len(snapshot["models"]) + (self.model.findData(chosen["model"]) < 0):
                self.model.clear()
                for key, text, _resolutions in snapshot["models"]:
                    self.model.addItem(text, key)
                if self.model.findData(chosen["model"]) < 0:
                    self.model.addItem(chosen["model"], chosen["model"])
            self.model.setCurrentIndex(self.model.findData(chosen["model"]))
            writers = snapshot.get("writers") or [("local", "Rin's local model (free)")]
            if self.writer.count() != len(writers) + (self.writer.findData(chosen["writer"]) < 0):
                self.writer.clear()
                for key, text in writers:
                    self.writer.addItem(text, key)
                if self.writer.findData(chosen["writer"]) < 0:
                    self.writer.addItem(chosen["writer"], chosen["writer"])
            self.writer.setCurrentIndex(self.writer.findData(chosen["writer"]))
        finally:
            self._populating = False
        seconds = chosen["shots"] * chosen["shot_seconds"]
        words = chosen["shots"] * max(6, int(chosen["shot_seconds"] * 2.3))
        self.length_note.setText(f"about {seconds + 5} seconds  ·  about {words} words of story"
                                 f"  ·  about ${snapshot['video_cost']:.2f} to film")
        left = max(0.0, chosen["daily_budget_usd"] - snapshot["spent_today"])
        self.money.setText(
            f"Each video is {chosen['shots']} clips of {chosen['shot_seconds']} seconds ({seconds} s, {chosen['resolution']}) "
            f"and costs about ${snapshot['video_cost']:.2f} to film"
            + (", plus a few cents for the story. " if chosen["writer"] != "local" else ". ")
            + ("There is no OPENAI_API_KEY in .env, so her local model writes for now. "
               if chosen["writer"] != "local" and not snapshot.get("cloud_writer_ready", True) else "") +
            f"${snapshot['spent_today']:.2f} of today's ${chosen['daily_budget_usd']:.2f} is spent"
            + (f"; that leaves room for {int(left // snapshot['video_cost'])} more." if snapshot["video_cost"] > 0 else ".")
            + (f"  fal.ai balance: ${snapshot['fal_balance']:.2f}." if snapshot.get("fal_balance") is not None else ""))
        channel = snapshot.get("channel")
        if snapshot.get("connecting"):
            self.channel.setText("Waiting for the sign-in in your browser…")
            self.connect_button.setEnabled(False)
        elif channel:
            self.channel.setText(f"Posting to: {channel.get('title') or 'YouTube'}")
            self.connect_button.setText("Disconnect")
            self.connect_button.setEnabled(True)
        else:
            self.channel.setText("YouTube is not connected")
            self.connect_button.setText("Connect YouTube")
            self.connect_button.setEnabled(not any(item["key"] == "youtube_client" for item in snapshot["setup"]))
        set_tone(self.channel, "mint" if channel else "gold")
        totals = {"works": counts["works"], "needs": counts["needs_you"], "posted": counts["live"]}
        for name, text, _states in TABS:
            number = totals.get(name)
            self.tab_buttons[name].setText(f"{text}  {number}" if number else text)
        self.working.setText("Rin is working in the studio" if snapshot.get("worker_running") else "")
        self._render_banner()
        self._fill()

    def _fill(self):
        snapshot = self._snapshot
        if not snapshot.get("episodes") and self._tab != "learned":
            self.table.setRowCount(0)
            self._rows = []
            self.empty.setText(EMPTY.get(self._tab, ""))
            self.empty.show()
            self._show_detail(None)
            return
        if self._tab == "learned":
            self._fill_learned()
            return
        states = next(states for name, _text, states in TABS if name == self._tab)
        rows = [row for row in snapshot.get("episodes", []) if row["state"] in states]
        signature = json.dumps([(row["id"], row["state"], row["detail"], row["updated_at"], row["score"],
                                 [(post["state"], (post.get("latest") or {}).get("at")) for post in row.get("posts", [])])
                                for row in rows])
        if signature == self._signature:
            return
        self._signature = signature
        self._rows = rows
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        chosen_row = 0
        for index, row in enumerate(rows):
            tone = STATE_TONE.get(row["state"])
            self.table.setItem(index, 0, _item(row["title"] or (row["premise"] and f"“{row['premise'][:70]}”")
                                               or "A new story (not written yet)"))
            self.table.setItem(index, 1, _item(STATE_TEXT.get(row["state"], row["state"]), tone=tone))
            self.table.setItem(index, 2, _item(f"{row['score']:.2f}" if row["score"] is not None else "—"))
            self.table.setItem(index, 3, _item(ago(row["updated_at"])))
            if row["id"] == self._selected:
                chosen_row = index
        self.table.blockSignals(False)
        self.empty.setVisible(not rows)
        self.empty.setText(EMPTY.get(self._tab, "") if not rows else "")
        if rows:
            self.table.selectRow(chosen_row)
            self._show_detail(rows[chosen_row])
        else:
            self._show_detail(None)

    def _fill_learned(self):
        snapshot = self._snapshot
        scored = snapshot.get("learning_from", 0)
        share = int(round(100 * (snapshot.get("settings") or {}).get("explore_share", 0.3)))
        self.learned_note.setText(
            "A score runs from 0 to 1: half is first-day views against Rin's own usual first day, the rest is how much "
            "of the video people watched and how many liked or commented. "
            + (f"She is learning from {scored} scored video{'s' if scored != 1 else ''}. " if scored >= 3 else
               f"{scored} video{'s have' if scored != 1 else ' has'} a score so far; until three do, she only tries "
               "different kinds of story. ")
            + f"After that about {share}% of her videos still try something untested, so she never settles on one format "
              "because of a couple of lucky days.")
        rows = snapshot.get("learned") or []
        self.learned.setRowCount(len(rows))
        previous = None
        for index, row in enumerate(rows):
            group = f"{'Explainer' if row.get('kind') == 'explainer' else 'Story'} · {row.get('label', row['dimension'])}"
            self.learned.setItem(index, 0, _item(group if group != previous else ""))
            previous = group
            self.learned.setItem(index, 1, _item(row["value"].capitalize()))
            self.learned.setItem(index, 2, _item(str(row["made"]) if row["made"] else "—"))
            self.learned.setItem(index, 3, _item(str(row["scored"]) if row["scored"] else "—"))
            mean = row["mean"]
            self.learned.setItem(index, 4, _item(f"{mean:.2f}" if mean is not None else "—",
                                                 tone=None if mean is None else "mint" if mean >= 0.6 else
                                                 "error" if mean < 0.35 else None))

    # ---- one video --------------------------------------------------------------------

    def _row_selected(self):
        index = self.table.currentRow()
        if 0 <= index < len(self._rows):
            self._selected = self._rows[index]["id"]
            self._show_detail(self._rows[index])

    def _show_detail(self, row: dict | None):
        signature = None if row is None else json.dumps(
            [row["id"], row["state"], row["detail"], row["score"], row["title"],
             [(post["state"], (post.get("latest") or {}).get("at")) for post in row.get("posts", [])]])
        if signature == self._detail_signature and (row is not None or self.detail.count()):
            return
        self._detail_signature = signature
        _clear(self.detail)
        if row is None:
            self.detail.addWidget(label("Select a video to see its story, what happened to it, and what you can do.",
                                        "Muted", True))
            self.detail.addStretch()
            return
        plan = row.get("plan") or {}
        self.detail.addWidget(label(row["title"] or "A new story", "Heading", True))
        pill = label(STATE_TEXT.get(row["state"], row["state"]).upper(), "StatusPill")
        set_tone(pill, STATE_TONE.get(row["state"], "neutral"))
        line = QHBoxLayout()
        line.addWidget(pill)
        line.addStretch()
        self.detail.addLayout(line)
        if row["detail"]:
            self.detail.addWidget(label(row["detail"], wrap=True))

        actions = []
        video = row.get("video") or ""
        if video and row["state"] != "discarded":
            actions.append(button("Watch it", lambda _checked=False, row=row: self._watch(row),
                                  "ActionButton" if row["state"] == "review" else ""))
        if row["state"] == "review":
            channel = (self._snapshot.get("channel") or {}).get("title")
            privacy = (self._snapshot.get("settings") or {}).get("privacy", "public")
            actions.append(button(f"Post to {channel} ({privacy})" if channel else f"Post it ({privacy})",
                                  lambda _checked=False, row=row: self.studio.approve(row["id"]), "ActionButton"))
        if row["state"] in ("failed", "waiting") and row.get("resume"):
            actions.append(button("Try again" if row["state"] == "failed" else "Check again",
                                  lambda _checked=False, row=row: self.studio.retry(row["id"]), "ActionButton"))
        for post in row.get("posts", []):
            if post.get("url"):
                actions.append(button("Open on YouTube", lambda _checked=False, url=post["url"]: self._open(url)))
        if row["state"] not in ("posting", "posted", "scored", "discarded"):
            actions.append(button("Discard", lambda _checked=False, row=row: self._discard(row), "QuietButton"))
        if actions:
            line = QHBoxLayout()
            line.setSpacing(8)
            for widget in actions:
                line.addWidget(widget)
            line.addStretch()
            self.detail.addLayout(line)

        for post in row.get("posts", []):
            latest = post.get("latest")
            if latest:
                watched = f"  ·  {latest['watched_pct']:.0f}% watched" if latest.get("watched_pct") is not None else ""
                self.detail.addWidget(label("NUMBERS", "Eyebrow"))
                self.detail.addWidget(label(
                    f"{_number(latest['views'])} views  ·  {_number(latest['likes'])} likes  ·  "
                    f"{_number(latest['comments'])} comments{watched}   (read {ago(latest['at'])}, "
                    f"{latest['hours']:.0f} hours after posting)", wrap=True))
            if post.get("comments"):
                self.detail.addWidget(label("WHAT VIEWERS SAID", "Eyebrow"))
                self.detail.addWidget(label("\n".join(f"“{text}”" for text in post["comments"][:6]), "Muted", True))
        if plan.get("claims"):
            heading = label("CHECK THESE FACTS BEFORE POSTING", "Eyebrow")
            set_tone(heading, "gold")
            self.detail.addWidget(heading)
            self.detail.addWidget(label("\n".join(f"•  {claim}" for claim in plan["claims"]), wrap=True))
            if plan.get("sources"):
                self.detail.addWidget(label("Looked up at:\n" + "\n".join(plan["sources"][:6]), "Small", True))
            else:
                self.detail.addWidget(label("No sources were looked up for this script, so these rest on the writer's "
                                            "memory alone.", "Small", True))
        if row.get("why"):
            self.detail.addWidget(label("WHY THIS ONE", "Eyebrow"))
            self.detail.addWidget(label(f"{MODE_TEXT.get(row['mode'], '')}. {row['why']}".lstrip(". "), "Muted", True))
        if plan.get("shots"):
            self.detail.addWidget(label("THE SCRIPT" if plan.get("kind") == "explainer" else "THE STORY", "Eyebrow"))
            if plan.get("logline"):
                self.detail.addWidget(label(plan["logline"], "Muted", True))
            self.detail.addWidget(label("\n".join(f"{index}.  {shot['narration']}" for index, shot in
                                                  enumerate(plan["shots"], 1)), wrap=True))
            if plan.get("question"):
                self.detail.addWidget(label(f"Ends by asking: {plan['question']}  (1: {plan['options'][0]}  /  "
                                            f"2: {plan['options'][1]})", "Muted", True))
            attrs = row.get("attrs") or {}
            if attrs:
                self.detail.addWidget(label("  ·  ".join(str(value).capitalize() for value in attrs.values()), "Small", True))
        elif row.get("premise"):
            self.detail.addWidget(label("YOUR PREMISE", "Eyebrow"))
            self.detail.addWidget(label(row["premise"], "Muted", True))
        events = self.studio.events(row["id"])
        if events:
            self.detail.addWidget(label("WHAT HAPPENED", "Eyebrow"))
            self.detail.addWidget(label("\n".join(f"{ago(event['at'])}:  {event['text']}" for event in events[-8:]),
                                        "Small", True))
        self.detail.addStretch()

    # ---- actions ----------------------------------------------------------------------

    def _confirm(self, title: str, text: str, accept: str) -> bool:
        box = QMessageBox(QMessageBox.Icon.Question, title, text, parent=self)
        yes = box.addButton(accept, QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is yes

    def _save(self, **changes):
        if not self._populating:
            self.studio.save_settings(**changes)

    def _make(self):
        self._notice = None
        if self.studio.make(self.premise.text().strip()):
            self.premise.clear()
            self.set_tab("works")

    def _toggle_auto(self, checked: bool):
        if self._populating:
            return
        chosen = self._snapshot.get("settings") or {}
        if checked and not self._confirm(
                "Let Rin make videos on her own?",
                f"Rin will start up to {chosen.get('videos_per_day', 1)} video(s) a day by herself while this app is open, "
                f"spending at most ${chosen.get('daily_budget_usd', 0):.2f} a day on filming. "
                + ("Each finished video still waits for you before it is posted."
                   if chosen.get("ask_before_posting", True) else "She also posts them without asking."),
                "Let her"):
            self._populating = True
            self.auto_box.setChecked(False)
            self._populating = False
            return
        self.studio.save_settings(auto=checked)

    def _toggle_ask(self, checked: bool):
        if self._populating:
            return
        if not checked and not self._confirm(
                "Post without asking?",
                "Rin will upload every finished video to the connected channel without showing it to you first. "
                "You can turn this back on at any time.", "Post without asking"):
            self._populating = True
            self.ask_box.setChecked(True)
            self._populating = False
            return
        self.studio.save_settings(ask_before_posting=checked)

    def _connect(self):
        self._notice = None
        if self._snapshot.get("channel"):
            if self._confirm("Disconnect YouTube?", "Rin will no longer be able to post or read numbers until you "
                                                    "connect a channel again. Posted videos stay up.", "Disconnect"):
                self.studio.disconnect_youtube()
        else:
            self.studio.connect_youtube()

    def _discard(self, row: dict):
        spent = bool(row.get("video")) or row["state"] in ("filming", "editing")
        if spent and not self._confirm("Discard this video?", "It will not be posted, and Rin learns nothing from it. "
                                                              "What was spent filming it is not refunded.", "Discard"):
            return
        self.studio.discard(row["id"])

    def _watch(self, row: dict):
        if row.get("video"):
            QDesktopServices.openUrl(QUrl.fromLocalFile(row["video"]))

    @staticmethod
    def _open(url: str):
        QDesktopServices.openUrl(QUrl(url))
