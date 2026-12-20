"""The Jobs page: find roles, tell Rin to apply, watch progress, fix what needs you.

One list per question the user actually has:
    Find jobs    - search Lockheed Martin / Northrop Grumman, see how each role fits, pick roles;
                   switch on auto-apply to let Rin pick the ones that fit
    In progress  - what Rin is applying to right now, with her live stage
    Needs you    - each blocked job with the single action that unblocks it
    Sent         - every application on file, with the employer's current status
"""
from __future__ import annotations

import json
import time

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
    QLineEdit, QMessageBox, QPlainTextEdit, QScrollArea, QSpinBox, QSplitter, QStackedWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from autonomy.eightfold.tenants import TENANTS
from autonomy.eightfold.worker import SIGN_IN_STAGE
from .jobs import TABS
from .ui import ago, button, label, panel, set_tone

STATE_TEXT = {
    "queued": "Waiting for Rin", "working": "Applying now", "needs_sign_in": "Sign-in needed",
    "needs_answers": "Needs your answer", "needs_terms": "Certification to accept", "needs_setup": "Setup needed",
    "ready": "Practice run done", "submitted": "Sent", "unconfirmed": "Check the employer site",
    "already_applied": "Already applied", "applied_by_you": "You applied", "failed": "Didn't go through",
    "closed": "Posting closed", "cancelled": "Removed",
}
STATE_TONE = {
    "working": "mint", "submitted": "mint", "already_applied": "mint", "applied_by_you": "mint",
    "needs_sign_in": "gold", "needs_answers": "gold", "needs_terms": "gold", "needs_setup": "gold", "ready": "gold",
    "unconfirmed": "error", "failed": "error",
}
TONE_COLOR = {"mint": "#8ee1c3", "gold": "#e5bf82", "error": "#f0a7ac", "neutral": "#a3b1bb"}
LEVEL_TEXT = {"entry": "Early career", "senior": "Senior / other", "open": ""}
# The employer's own status for a sent application, sorted into what it means for you.
STATUS_TEXT = {"action": "Action needed", "review": "Under review", "received": "Received",
               "rejected": "Rejected", "closed": "Position closed"}
STATUS_TONE = {"action": "gold", "review": "mint", "received": "neutral", "rejected": "error", "closed": "neutral"}
SENT_FILTERS = (("All applications", ""), ("Action needed", "action"), ("Under review", "review"),
                ("Received", "received"), ("Rejected or closed", "ended"))
DEGREE_CHOICES = (("Choose…", ""), ("High school diploma", "highschool"), ("Associate's degree", "associate"),
                  ("Bachelor's degree", "bachelor"), ("Master's degree", "master"), ("Doctorate", "doctorate"))


def _item(text: str, *, tone: str | None = None, data=None) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
    if tone:
        item.setForeground(QColor(TONE_COLOR[tone]))
    if data is not None:
        item.setData(Qt.ItemDataRole.UserRole, data)
    return item


def _table(headers: list[str], stretch: int, widths: dict[int, int] | None = None) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setObjectName("RecordsTable")
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().hide()
    table.setShowGrid(False)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setAlternatingRowColors(False)
    table.setWordWrap(False)
    table.verticalHeader().setDefaultSectionSize(40)
    header = table.horizontalHeader()
    header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.setTextElideMode(Qt.TextElideMode.ElideRight)
    header.setHighlightSections(False)
    for column in range(len(headers)):
        if column == stretch:
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        elif widths and column in widths:
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            table.setColumnWidth(column, widths[column])
        else:
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
    return table


def _rows_of(buttons: list, per_row: int = 2) -> QVBoxLayout:
    """Lay buttons out a few per line so a narrow panel never needs to scroll sideways."""
    box = QVBoxLayout()
    box.setSpacing(8)
    for start in range(0, len(buttons), per_row):
        line = QHBoxLayout()
        line.setSpacing(8)
        for widget in buttons[start:start + per_row]:
            line.addWidget(widget)
        line.addStretch()
        box.addLayout(line)
    return box


def _clear(layout) -> None:
    """Remove everything from a layout right now (not on a later event-loop pass)."""
    while layout.count():
        entry = layout.takeAt(0)
        widget, child = entry.widget(), entry.layout()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()
        elif child is not None:
            _clear(child)
            child.deleteLater()


class TermsDialog(QDialog):
    """Show the employer's certification text and record that the user accepted it."""

    def __init__(self, employer: str, legal_name: str, paragraphs: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{employer} certification")
        self.setMinimumSize(640, 560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        layout.addWidget(label(f"Before Rin signs {employer} applications", "Heading"))
        layout.addWidget(label(
            f"This is the text on {employer}'s application form that your signature agrees to. Rin answers every "
            "question from your saved facts and stops to ask when she has no saved answer.", "Muted", True))
        text = QPlainTextEdit("\n\n".join(paragraphs))
        text.setReadOnly(True)
        text.setObjectName("LegalText")
        layout.addWidget(text, 1)
        self.confirm = QCheckBox(f'I have read this. Rin may answer "I agree" and sign as "{legal_name}" on my '
                                 f"{employer} applications.")
        layout.addWidget(self.confirm)
        actions = QHBoxLayout()
        actions.addStretch()
        actions.addWidget(button("Not now", self.reject, "QuietButton"))
        self.accept_button = button("Accept and continue", self.accept, "ActionButton")
        self.accept_button.setEnabled(False)
        self.confirm.toggled.connect(self.accept_button.setEnabled)
        actions.addWidget(self.accept_button)
        layout.addLayout(actions)


class SetupDialog(QDialog):
    """Signing name, browser visibility, daily limit, and the answers Rin has saved."""

    def __init__(self, jobs, parent=None):
        super().__init__(parent)
        self.jobs = jobs
        self.setWindowTitle("Signing and answers")
        self.setMinimumSize(660, 600)
        snapshot = jobs.snapshot()
        setup, settings = snapshot.get("setup", {}), snapshot.get("settings", {})
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        layout.addWidget(label("Your signature", "Heading"))
        layout.addWidget(label("Applications end with a typed signature. Rin types exactly this name.", "Muted", True))
        name_row = QHBoxLayout()
        self.name = QLineEdit(setup.get("legal_name", ""))
        self.name.setPlaceholderText("Full legal name")
        name_row.addWidget(self.name, 1)
        name_row.addWidget(button("Save name", self._save_name))
        layout.addLayout(name_row)
        self.status = label("", "Gold", True)
        layout.addWidget(self.status)
        problems = setup.get("problems") or []
        layout.addWidget(label("Resume: " + (setup.get("resume") or "none imported")
                               + ("" if not problems else "   ·   " + " ".join(problems)), "Small", True))

        layout.addWidget(label("How Rin applies", "Heading"))
        self.show_browser = QCheckBox("Show the browser window while Rin fills in applications")
        self.show_browser.setChecked(bool(settings.get("show_browser", True)))
        layout.addWidget(self.show_browser)
        self.refresh_statuses = QCheckBox("While Rin is open, re-read my application statuses from the employers every 6 hours")
        self.refresh_statuses.setChecked(bool(settings.get("refresh_statuses", True)))
        self.refresh_statuses.setToolTip("Off: statuses are read only when you sign in, when Rin applies, or when you press Refresh from employers.")
        layout.addWidget(self.refresh_statuses)
        limit_row = QHBoxLayout()
        limit_row.addWidget(label("Most applications to send per day"))
        self.limit = QSpinBox()
        self.limit.setRange(1, 50)
        self.limit.setValue(int(settings.get("daily_limit", 25)))
        limit_row.addWidget(self.limit)
        limit_row.addStretch()
        layout.addLayout(limit_row)

        layout.addWidget(label("Answers you gave when a form asked something new", "Heading"))
        layout.addWidget(label("Rin reuses these whenever the same question appears. Remove one to be asked again.", "Muted", True))
        self.answers = _table(["QUESTION", "YOUR ANSWER", ""], 0, {1: 170, 2: 96})
        layout.addWidget(self.answers, 1)
        self._fill_answers(setup.get("saved_answers") or [])
        accepted = setup.get("accepted_terms") or {}
        layout.addWidget(label("Certification accepted for: " + (", ".join(
            TENANTS[key].employer for key in accepted if key in TENANTS) or "no employer yet"), "Small", True))
        actions = QHBoxLayout()
        actions.addStretch()
        actions.addWidget(button("Done", self._done, "ActionButton"))
        layout.addLayout(actions)

    def _fill_answers(self, saved):
        self.answers.setRowCount(len(saved))
        for row, entry in enumerate(saved):
            answer = entry["answer"]
            self.answers.setItem(row, 0, _item(entry.get("label") or entry["key"]))
            self.answers.setItem(row, 1, _item(("Yes" if answer else "No") if isinstance(answer, bool) else str(answer)))
            remove = button("Remove", lambda checked=False, key=entry["key"], line=row: self._remove(key, line), "QuietButton")
            self.answers.setCellWidget(row, 2, remove)

    def _remove(self, key, line):
        self.jobs.forget_answer(key)
        self.answers.setRowHidden(line, True)

    def _save_name(self):
        ok = self.jobs.set_legal_name(self.name.text())
        self.status.setText("Saved." if ok else "Type your full legal name.")

    def _done(self):
        self.jobs.save_settings(show_browser=self.show_browser.isChecked(), daily_limit=self.limit.value(),
                                refresh_statuses=self.refresh_statuses.isChecked())
        self.accept()


class CriteriaDialog(QDialog):
    """What you bring and what you want: the facts behind every fit score and auto-apply."""

    def __init__(self, jobs, parent=None):
        super().__init__(parent)
        self.jobs = jobs
        self.setWindowTitle("What Rin looks for")
        self.setMinimumSize(700, 640)
        criteria = jobs.snapshot().get("criteria") or {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(10)
        layout.addWidget(label("What you bring", "Heading"))
        layout.addWidget(label("Degree and experience lines in a posting are checked against these, and they must be met. "
                               "A degree above the one asked counts for experience the way employers count it "
                               "(a Master's for 2 years, a Doctorate for 5).", "Muted", True))
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        self.degree = QComboBox()
        for text_, value in DEGREE_CHOICES:
            self.degree.addItem(text_, value)
        self.degree.setCurrentIndex(max(0, self.degree.findData(criteria.get("degree", ""))))
        self.field = QLineEdit(criteria.get("degree_field", ""))
        self.field.setPlaceholderText("Field of study, for example: Mechanical Engineering")
        self.years = QSpinBox()
        self.years.setRange(0, 40)
        self.years.setValue(int(criteria.get("years_experience", 0)))
        grid.addWidget(label("Highest degree"), 0, 0)
        grid.addWidget(self.degree, 0, 1)
        grid.addWidget(self.field, 0, 2)
        grid.addWidget(label("Years of full-time experience"), 1, 0)
        grid.addWidget(self.years, 1, 1)
        grid.setColumnStretch(2, 1)
        layout.addLayout(grid)

        layout.addWidget(label("What you want", "Heading"))
        columns = QHBoxLayout()
        columns.setSpacing(14)
        left, right = QVBoxLayout(), QVBoxLayout()
        left.addWidget(label("Kinds of work, one per line. Rin rates each posting's duties against these.", "Small", True))
        self.interests = QPlainTextEdit("\n".join(criteria.get("interests") or []))
        left.addWidget(self.interests, 1)
        right.addWidget(label("Searches auto-apply runs, one per line (the words you would type in Find jobs).", "Small", True))
        self.searches = QPlainTextEdit("\n".join(criteria.get("searches") or []))
        right.addWidget(self.searches, 1)
        columns.addLayout(left, 1)
        columns.addLayout(right, 1)
        layout.addLayout(columns, 1)

        layout.addWidget(label("Auto-apply", "Heading"))
        row = QHBoxLayout()
        row.setSpacing(12)
        self.employers = {}
        for key, item in TENANTS.items():
            box = QCheckBox(item.employer)
            box.setChecked(key in (criteria.get("employers") or []))
            self.employers[key] = box
            row.addWidget(box)
        self.location = QLineEdit(criteria.get("location", ""))
        self.location.setPlaceholderText("Only in this city or state (blank: anywhere in the U.S.)")
        row.addWidget(self.location, 1)
        layout.addLayout(row)
        numbers = QHBoxLayout()
        numbers.setSpacing(10)

        def spin(title, key, low, high, suffix):
            box = QSpinBox()
            box.setRange(low, high)
            box.setValue(int(criteria.get(key, low)))
            box.setSuffix(suffix)
            numbers.addWidget(label(title))
            numbers.addWidget(box)
            return box
        self.min_quals = spin("Basic qualifications met, at least", "min_qualifications", 0, 100, " %")
        self.min_interest = spin("Interest match, at least", "min_interest", 0, 100, " %")
        numbers.addStretch()
        layout.addLayout(numbers)
        numbers = QHBoxLayout()
        numbers.setSpacing(10)
        self.max_age = spin("Posted within", "max_age_days", 1, 90, " days")
        self.hours = spin("Check every", "check_hours", 1, 24, " h")
        numbers.addStretch()
        layout.addLayout(numbers)
        layout.addWidget(label("Only U.S. postings are auto-applied, and never a senior, lead, manager or intern title. "
                               "The daily limit under Signing and answers applies.", "Small", True))
        actions = QHBoxLayout()
        actions.addStretch()
        actions.addWidget(button("Cancel", self.reject, "QuietButton"))
        actions.addWidget(button("Save", self._save, "ActionButton"))
        layout.addLayout(actions)

    def _save(self):
        lines = lambda editor: [line.strip() for line in editor.toPlainText().splitlines() if line.strip()]  # noqa: E731
        self.jobs.save_criteria(
            degree=self.degree.currentData(), degree_field=self.field.text().strip(), years_experience=self.years.value(),
            interests=lines(self.interests), searches=lines(self.searches),
            employers=[key for key, box in self.employers.items() if box.isChecked()], location=self.location.text().strip(),
            min_qualifications=self.min_quals.value(), min_interest=self.min_interest.value(),
            max_age_days=self.max_age.value(), check_hours=self.hours.value())
        self.accept()


class JobsPage(QWidget):
    def __init__(self, jobs, parent=None):
        super().__init__(parent)
        self.jobs = jobs
        self._tab = "find"
        self._rows: list[dict] = []
        self._snapshot: dict = {}
        self._results: list[dict] = []
        self._next_start = None
        self._query = ("lockheed", "", "")
        self._total = 0
        self._selected_key = None
        self._detail_signature = None
        self._fit_signature = None
        self._fit_key = None
        self._fits: dict = {}
        self._was_scoring = False
        self._queue_shown = None
        self._editors: list[tuple[dict, QWidget]] = []
        self._build()
        jobs.changed.connect(self.render)
        jobs.search_ready.connect(self._on_search)
        jobs.notice.connect(self._on_notice)

    # ---- layout -----------------------------------------------------------------------

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.banner = QFrame()
        self.banner.setObjectName("JobsBanner")
        banner = QHBoxLayout(self.banner)
        banner.setContentsMargins(18, 13, 14, 13)
        banner.setSpacing(12)
        self.banner_text = label("", "Subheading", True)
        banner.addWidget(self.banner_text, 1)
        self.banner_action = button("", lambda: None, "ActionButton")
        self.banner_secondary = button("", lambda: None, "QuietButton")
        banner.addWidget(self.banner_secondary)
        banner.addWidget(self.banner_action)
        layout.addWidget(self.banner)

        tabs = QHBoxLayout()
        tabs.setSpacing(8)
        self.tab_group = QButtonGroup(self)
        self.tab_group.setExclusive(True)
        self.tab_buttons = {}
        for key, text in (("find", "Find jobs"), ("progress", "In progress"), ("needs", "Needs you"), ("sent", "Sent")):
            tab = button(text, lambda checked=False, name=key: self.set_tab(name), "FilterButton")
            tab.setCheckable(True)
            self.tab_group.addButton(tab)
            self.tab_buttons[key] = tab
            tabs.addWidget(tab)
        tabs.addStretch()
        self.notice_label = label("", "Small", True)
        self.notice_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tabs.addWidget(self.notice_label, 2)
        tabs.addWidget(button("Signing and answers", self.open_setup, "QuietButton"))
        layout.addLayout(tabs)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._find_page())
        self.stack.addWidget(self._queue_page())
        layout.addWidget(self.stack, 1)
        self.set_tab("find")

    def _find_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        self.auto_strip = QFrame()
        self.auto_strip.setObjectName("JobsBanner")
        strip = QHBoxLayout(self.auto_strip)
        strip.setContentsMargins(16, 9, 12, 9)
        strip.setSpacing(12)
        self.auto_toggle = QCheckBox("Auto-apply")
        self.auto_toggle.setToolTip("Rin looks for new postings that fit you and applies to them on her own.")
        self.auto_toggle.clicked.connect(self._toggle_auto)
        strip.addWidget(self.auto_toggle)
        self.auto_text = label("", "Small", True)
        strip.addWidget(self.auto_text, 1)
        self.matches_button = button("Show matches", self._show_matches, "QuietButton")
        self.matches_button.setToolTip("List the postings Rin's checks scored as a match, from both employers.")
        strip.addWidget(self.matches_button)
        self.check_button = button("Check now", self.jobs.check_now, "QuietButton")
        strip.addWidget(self.check_button)
        strip.addWidget(button("What Rin looks for", self.open_criteria, "QuietButton"))
        outer.addWidget(self.auto_strip)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        left, layout = panel()
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(9)
        search = QHBoxLayout()
        search.setSpacing(9)
        self.employer = QComboBox()
        for key, item in TENANTS.items():
            self.employer.addItem(item.employer, key)
        self.employer.setMinimumWidth(170)
        self.query = QLineEdit()
        self.query.setPlaceholderText("Job title or keywords, for example: systems engineer")
        self.location = QLineEdit()
        self.location.setPlaceholderText("City or state (optional)")
        self.location.setMaximumWidth(210)
        self.query.returnPressed.connect(self.search)
        self.location.returnPressed.connect(self.search)
        self.search_button = button("Search", self.search, "ActionButton")
        search.addWidget(self.employer)
        search.addWidget(self.query, 1)
        search.addWidget(self.location)
        search.addWidget(self.search_button)
        layout.addLayout(search)

        options = QHBoxLayout()
        options.setSpacing(10)
        self.sort = QComboBox()
        for text_, value in (("Newest first", "newest"), ("Best fit first", "fit")):
            self.sort.addItem(text_, value)
        self.posted = QComboBox()
        for text_, days in (("Posted any time", 0), ("Last 24 hours", 1), ("Last 3 days", 3), ("Last 7 days", 7),
                            ("Last 14 days", 14), ("Last 30 days", 30)):
            self.posted.addItem(text_, days)
        for combo in (self.sort, self.posted):
            combo.setObjectName("CompactCombo")
            combo.currentIndexChanged.connect(self._show_results)
            options.addWidget(combo)
        self.early_only = QCheckBox("Hide senior / intern")
        self.hide_applied = QCheckBox("Hide applied")
        self.us_only = QCheckBox("U.S. only")
        for box in (self.early_only, self.hide_applied, self.us_only):
            box.setChecked(True)
            box.toggled.connect(self._show_results)
            options.addWidget(box)
        options.addStretch()
        layout.addLayout(options)
        self.result_summary = label("Search an employer to see its newest openings.", "Small")
        layout.addWidget(self.result_summary)

        self.results = _table(["", "ROLE", "LOCATION", "POSTED", "FIT", "STATUS"], 1, {0: 40, 2: 150, 3: 104, 4: 118, 5: 128})
        self.results.verticalHeader().setDefaultSectionSize(31)
        self.results.itemChanged.connect(self._selection_changed)
        self.results.itemSelectionChanged.connect(self._result_selected)
        self.results.cellDoubleClicked.connect(lambda row, column: self._open(self._visible[row]["job_url"]))
        self.results.horizontalHeaderItem(4).setToolTip("Share of the basic qualifications you meet / how well the work matches what you want")
        self.results.setToolTip("Tick the roles you want. Click a role to see how it fits; double-click to open its posting.")
        layout.addWidget(self.results, 1)

        bottom = QHBoxLayout()
        bottom.setSpacing(9)
        self.more_button = button("Load 100 more", self._more, "QuietButton")
        self.more_button.hide()
        bottom.addWidget(self.more_button)
        self.link = QLineEdit()
        self.link.setPlaceholderText("Or paste a Lockheed Martin / Northrop Grumman posting link and press Enter")
        self.link.returnPressed.connect(self._apply_link)
        bottom.addWidget(self.link, 1)
        self.match_button = button("Tick matches", self._tick_matches, "QuietButton")
        self.match_button.setToolTip("Tick every shown role that Rin scored as a match.")
        bottom.addWidget(self.match_button)
        self.practice_button = button("Practice run", lambda: self._apply_selected(True))
        self.practice_button.setToolTip("Rin fills in the whole form and stops before Submit, so you can see exactly what she would send.")
        bottom.addWidget(self.practice_button)
        self.apply_button = button("Apply to selected", lambda: self._apply_selected(False), "ActionButton")
        bottom.addWidget(self.apply_button)
        layout.addLayout(bottom)
        splitter.addWidget(left)

        right, right_layout = panel()
        right_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("DetailBody")
        self.fit_detail = QVBoxLayout(body)
        self.fit_detail.setContentsMargins(20, 18, 20, 18)
        self.fit_detail.setSpacing(8)
        scroll.setWidget(body)
        right_layout.addWidget(scroll)
        splitter.addWidget(right)
        right.setMinimumWidth(310)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([760, 330])
        outer.addWidget(splitter, 1)
        self._visible: list[dict] = []
        self._selection_changed()
        self._show_fit(None)
        return page

    def _queue_page(self) -> QWidget:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        left, left_layout = panel()
        left_layout.setContentsMargins(14, 14, 14, 14)
        self.sent_bar = QWidget()
        bar = QHBoxLayout(self.sent_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(10)
        self.sent_filter = QComboBox()
        self.sent_filter.setObjectName("CompactCombo")
        for text_, value in SENT_FILTERS:
            self.sent_filter.addItem(text_, value)
        self.sent_filter.currentIndexChanged.connect(lambda *_: self._fill_queue())
        bar.addWidget(self.sent_filter)
        self.sent_note = label("", "Small")
        bar.addWidget(self.sent_note, 1)
        self.sync_button = button("Refresh from employers", self.jobs.refresh_statuses, "QuietButton")
        self.sync_button.setToolTip("Read every application and its current status from your employer accounts.")
        bar.addWidget(self.sync_button)
        left_layout.addWidget(self.sent_bar)
        self.queue = _table(["ROLE", "EMPLOYER", "STATUS", "UPDATED"], 0, {1: 140, 2: 165, 3: 104})
        self.queue.verticalHeader().setDefaultSectionSize(34)
        self.queue.itemSelectionChanged.connect(self._queue_selected)
        self.queue.cellDoubleClicked.connect(lambda row, column: self._open(self._rows[row]["job_url"]))
        left_layout.addWidget(self.queue, 1)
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
        self.detail.setSpacing(11)
        scroll.setWidget(body)
        right_layout.addWidget(scroll)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([690, 400])
        return splitter

    # ---- tabs and banner --------------------------------------------------------------

    def set_tab(self, name: str):
        self._tab = name
        self.tab_buttons[name].setChecked(True)
        self.stack.setCurrentIndex(0 if name == "find" else 1)
        if name != "find":
            self._detail_signature = None
            self._fill_queue()

    def render(self, snapshot: dict):
        if "error" in snapshot:
            self.notice_label.setText(snapshot["error"])
            return
        self._snapshot = snapshot
        rows = snapshot.get("rows", [])
        for key, title in (("progress", "In progress"), ("needs", "Needs you"), ("sent", "Sent")):
            count = sum(1 for row in rows if row["state"] in TABS[key])
            self.tab_buttons[key].setText(f"{title} · {count}" if count else title)
        self._render_banner(rows, snapshot)
        self._render_auto(snapshot)
        if self._tab != "find":
            self._fill_queue()
        states = snapshot.get("states") or {f'{row["tenant"]}/{row["job_id"]}': row["state"] for row in rows}
        changed = False
        for job in self._results:
            state = states.get(f'{job["tenant"]}/{job["job_id"]}', "")
            if job.get("state", "") != state:
                job["state"], changed = state, True
        fits = snapshot.get("fits") or {}
        scoring = bool((snapshot.get("scoring") or [0, 0])[1])
        finished = self._was_scoring and not scoring
        self._was_scoring = scoring
        if changed or (finished and self.sort.currentData() == "fit"):
            self._fits = fits
            self._show_results()
        elif fits != self._fits:
            self._fits = fits
            self._refresh_fit_cells()       # in place: the list keeps its position while scores arrive
        self._update_summary()
        if self._fit_key:
            self._show_fit(next((job for job in self._visible if self._name(job) == self._fit_key), None))

    def _render_auto(self, snapshot):
        criteria, scout = snapshot.get("criteria") or {}, snapshot.get("scout") or {}
        problems = snapshot.get("criteria_problems") or []
        on = bool(criteria.get("auto_apply"))
        self.auto_toggle.setChecked(on)
        set_tone(self.auto_strip, "mint" if on and not problems else "neutral")
        rule = (f"{criteria.get('min_qualifications', 70)}% of the basic qualifications, "
                f"{criteria.get('min_interest', 70)}% interest, degree and experience met")
        if problems:
            text_ = "Set up first: " + " ".join(problems)
        elif scout.get("running"):
            text_ = "Looking for new postings that fit you…"
        elif on:
            text_ = f"On. Every {criteria.get('check_hours', 3)} h Rin applies to new U.S. postings that fit ({rule})."
        else:
            text_ = f"Off. When on, Rin applies on her own to new U.S. postings that fit ({rule})."
        if scout.get("message") and not scout.get("running") and not problems:
            text_ += f"  Last check {ago(scout.get('at'))}: {scout['message']}"
        self.auto_text.setText(text_)
        self.check_button.setEnabled(not scout.get("running") and not problems)

    def _toggle_auto(self, checked: bool):
        snapshot = self.jobs.snapshot()
        if checked and snapshot.get("criteria_problems"):
            self.auto_toggle.setChecked(False)
            self.open_criteria()
            return
        if checked and not self._confirm_auto(snapshot):
            self.auto_toggle.setChecked(False)
            return
        self.jobs.save_criteria(auto_apply=bool(checked))
        if checked:
            self.jobs.check_now()

    def _confirm_auto(self, snapshot) -> bool:
        limit = (snapshot.get("settings") or {}).get("daily_limit", 25)
        answer = QMessageBox.question(
            self, "Turn on auto-apply?",
            "Rin will submit applications on her own, signed with your name, to new postings that fit what you set "
            f"under \"What Rin looks for\" - up to {limit} a day.\n\nEvery application she sends appears under Sent, "
            "and you can switch this off at any time.\n\nTurn it on?")
        return answer == QMessageBox.StandardButton.Yes

    def open_criteria(self):
        CriteriaDialog(self.jobs, self).exec()
        self.jobs.refresh()

    def _set_banner(self, tone, text, action=None, secondary=None):
        set_tone(self.banner, tone)
        self.banner_text.setText(text)
        for widget, spec in ((self.banner_action, action), (self.banner_secondary, secondary)):
            widget.setVisible(spec is not None)
            if spec is not None:
                widget.setText(spec[0])
                try:
                    widget.clicked.disconnect()
                except (RuntimeError, TypeError):
                    pass
                widget.clicked.connect(spec[1])

    def _render_banner(self, rows, snapshot):
        setup = snapshot.get("setup", {})
        by_state: dict[str, list[dict]] = {}
        for row in rows:
            by_state.setdefault(row["state"], []).append(row)
        signing_in = snapshot.get("signing_in")
        working = by_state.get("working", [])
        waiting = len(by_state.get("queued", []))
        if signing_in:
            self._set_banner("gold", f"Finish signing in to {TENANTS[signing_in].employer} in the Chrome window. "
                                     "It closes by itself when you are signed in.")
        elif working and str(working[0]["stage"] or "").startswith(SIGN_IN_STAGE):
            # Her window is open on the employer's sign-in page; nothing else is needed from this app.
            self._set_banner("gold", f"Sign in to {working[0]['employer']} in the Chrome window Rin has open. "
                             "She starts applying by herself as soon as you are in"
                             + (f" ({waiting + 1} applications are waiting)." if waiting else "."),
                             None, ("Stop", self.jobs.stop))
        elif setup.get("problems") or (not setup.get("legal_name") and rows):
            self._set_banner("gold", "One-time setup: " + (" ".join(setup.get("problems") or [])
                             or "add the legal name Rin should sign applications with."),
                             ("Signing and answers", self.open_setup))
        elif by_state.get("needs_sign_in"):
            blocked = by_state["needs_sign_in"]
            employer = blocked[0]["employer"]
            count = sum(1 for row in blocked if row["tenant"] == blocked[0]["tenant"])
            self._set_banner("gold", f"Rin's browser is signed out of {employer}. {count} application"
                             f"{'s are' if count != 1 else ' is'} waiting. Sign in once and she continues on her own.",
                             (f"Sign in to {employer}", lambda checked=False, key=blocked[0]["tenant"]: self.jobs.sign_in(key)))
        elif by_state.get("needs_terms"):
            row = by_state["needs_terms"][0]
            self._set_banner("gold", f"{row['employer']} shows certification text you have not accepted yet. "
                             "Read it once and Rin can sign for you.",
                             ("Read and accept", lambda checked=False, target=row: self.open_terms(target)))
        elif by_state.get("needs_answers"):
            count = len(by_state["needs_answers"])
            self._set_banner("gold", f"{count} application{'s need' if count != 1 else ' needs'} an answer only you can give. "
                             "Rin remembers it for every later form.",
                             ("Answer now", lambda checked=False, target=by_state["needs_answers"][0]: self.show_row(target)))
        elif working:
            row = working[0]
            self._set_banner("mint", f"Rin is applying: {row['title'] or row['job_id']} — {row['stage'] or 'starting'}"
                             + (f"   ·   {waiting} more waiting" if waiting else ""),
                             None, ("Stop after this one", self.jobs.stop))
        elif waiting and not snapshot.get("worker_running") and not snapshot.get("starting", True):
            # Left over from Stop or a shutdown: nothing runs until you say so.
            self._set_banner("gold", f"{waiting} application{'s are' if waiting != 1 else ' is'} waiting from before. "
                             "Rin is not working on them.",
                             ("Continue", self.jobs.resume), ("Remove them", self.jobs.clear_waiting))
        elif waiting:
            self._set_banner("mint", f"{waiting} application{'s' if waiting != 1 else ''} queued. Rin is starting.",
                             None, ("Stop", self.jobs.stop))
        elif by_state.get("failed") or by_state.get("unconfirmed"):
            count = len(by_state.get("failed", [])) + len(by_state.get("unconfirmed", []))
            target = (by_state.get("unconfirmed") or by_state.get("failed"))[0]
            self._set_banner("error", f"{count} application{'s' if count != 1 else ''} did not go through. "
                             "Open Needs you to see why and retry.",
                             ("Show me", lambda checked=False, target=target: self.show_row(target)))
        elif any(row.get("status_kind") == "action" for row in rows):
            waiting_on_you = [row for row in rows if row.get("status_kind") == "action"]
            self._set_banner("gold", f"{len(waiting_on_you)} application{'s' if len(waiting_on_you) != 1 else ''} "
                             f"need{'s' if len(waiting_on_you) == 1 else ''} something from you on the employer's site: "
                             f"\"{waiting_on_you[0].get('status', '')}\"",
                             ("Show me", lambda checked=False: self._show_sent("action")))
        else:
            sent = snapshot.get("counts", {}).get("sent", 0)
            self._set_banner("neutral", ("Pick roles and Rin applies with your saved facts. " if not sent else
                                         f"{sent} application{'s' if sent != 1 else ''} sent so far. ")
                             + "She only stops to ask when a form needs something new from you.")

    def _on_notice(self, tone, message):
        self.notice_label.setText(message)
        set_tone(self.notice_label, {"good": "mint", "warn": "gold"}.get(tone, "neutral"))
        QTimer.singleShot(12000, lambda text=message: self.notice_label.text() == text and self.notice_label.setText(""))

    # ---- find -------------------------------------------------------------------------

    @staticmethod
    def _name(job: dict) -> str:
        return f'{job["tenant"]}/{job["job_id"]}'

    def search(self):
        self._query = (self.employer.currentData(), self.query.text().strip(), self.location.text().strip())
        self._results, self._next_start = [], None
        self.search_button.setEnabled(False)
        self.result_summary.setText("Searching…")
        self.jobs.search(*self._query)

    def _more(self):
        if self._next_start is not None:
            self.more_button.setEnabled(False)
            self.jobs.search(*self._query, start=self._next_start)

    def _on_search(self, report):
        self.search_button.setEnabled(True)
        self.more_button.setEnabled(True)
        if "error" in report:
            self.result_summary.setText(report["error"])
            return
        known = {(job["tenant"], job["job_id"]) for job in self._results}
        self._results.extend(job for job in report["jobs"] if (job["tenant"], job["job_id"]) not in known)
        self._next_start, self._total = report.get("next_start"), report.get("total", 0)
        self._show_results()
        # Score what you could apply to, in the order shown.
        self.jobs.score([job for job in self._visible if job["level"] != "senior" and job["us"]
                         and job.get("state", "") not in TABS["sent"]])

    def _show_matches(self):
        """Fill the list with what Rin's own checks found, instead of a search."""
        jobs = self.jobs.matches()
        self._results, self._next_start, self._total = jobs, None, len(jobs)
        self._show_results()
        if not jobs:
            self.result_summary.setText("No matches are waiting. Press Check now to look for new postings.")

    def _fit_cell(self, job: dict) -> tuple[str, str]:
        """(text, tone) for the FIT column."""
        fit = self._fits.get(self._name(job))
        if not fit:
            return "", "neutral"
        eligible, quals, interest = fit
        if quals is None or interest is None:
            return "Not a fit", "neutral"
        return (f"✓ {quals}% · {interest}%", "mint") if eligible else (f"{quals}% · {interest}%", "neutral")

    def _show_results(self, *_):
        checked = {(job["tenant"], job["job_id"]) for job in self._checked()}
        days = self.posted.currentData() or 0
        cutoff = time.time() - days * 86400 if days else 0
        self._visible = [job for job in self._results
                         if not (self.early_only.isChecked() and job["level"] == "senior")
                         and not (self.hide_applied.isChecked() and job.get("state", "") in TABS["sent"])
                         and not (self.us_only.isChecked() and not job["us"])
                         and not (cutoff and (job.get("posted_ts") or 0) < cutoff)]
        if self.sort.currentData() == "fit":
            def rank(job):
                fit = self._fits.get(self._name(job))
                if not fit:
                    return (1, 0, 0)
                return (0, -int(bool(fit[0])), -min(fit[1] or 0, fit[2] or 0))
            self._visible.sort(key=lambda job: (*rank(job), -(job.get("posted_ts") or 0)))
        else:
            self._visible.sort(key=lambda job: -(job.get("posted_ts") or 0))
        scroll = self.results.verticalScrollBar().value()
        self.results.blockSignals(True)
        self.results.setRowCount(len(self._visible))
        selected = None
        for row, job in enumerate(self._visible):
            state = job.get("state", "")
            box = QTableWidgetItem()
            done = state in TABS["sent"] or state in TABS["progress"]
            box.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                         | (Qt.ItemFlag.NoItemFlags if done else Qt.ItemFlag.ItemIsUserCheckable))
            box.setCheckState(Qt.CheckState.Checked if (job["tenant"], job["job_id"]) in checked and not done
                              else Qt.CheckState.Unchecked)
            self.results.setItem(row, 0, box)
            title = _item(job["title"])
            title.setToolTip(job["title"] + "\n" + job["job_url"])
            self.results.setItem(row, 1, title)
            self.results.setItem(row, 2, _item(job["location"]))
            self.results.setItem(row, 3, _item(ago(job.get("posted_ts"))))
            self.results.setItem(row, 4, _item(*self._fit_cell(job)[:1], tone=self._fit_cell(job)[1]))
            status = STATE_TEXT.get(state) or ("" if job["us"] else "Outside U.S.") or LEVEL_TEXT.get(job["level"], "")
            self.results.setItem(row, 5, _item(status, tone=STATE_TONE.get(state, "neutral")))
            if self._name(job) == self._fit_key:
                selected = row
        if selected is not None:
            self.results.selectRow(selected)
        self.results.blockSignals(False)
        self.results.verticalScrollBar().setValue(scroll)
        self.more_button.setVisible(self._next_start is not None)
        self._update_summary()
        self._selection_changed()

    def _refresh_fit_cells(self):
        self.results.blockSignals(True)
        for row, job in enumerate(self._visible):
            text_, tone = self._fit_cell(job)
            item = self.results.item(row, 4)
            if item is not None and item.text() != text_:
                self.results.setItem(row, 4, _item(text_, tone=tone))
        self.results.blockSignals(False)

    def _update_summary(self):
        if not self._results:
            if self.search_button.isEnabled() and self._total == 0 and self._query[1:] != ("", "") and self.result_summary.text() == "Searching…":
                self.result_summary.setText("No openings matched. Try fewer keywords.")
            return
        done, total = (self._snapshot.get("scoring") or [0, 0])[:2]
        matches = sum(1 for job in self._visible if (self._fits.get(self._name(job)) or [False])[0])
        hidden = len(self._results) - len(self._visible)
        self.result_summary.setText(
            f"{len(self._visible)} shown" + (f", {hidden} hidden" if hidden else "") + f" of {self._total:,} open"
            + (f"   ·   {matches} match{'es' if matches != 1 else ''}" if matches else "")
            + (f"   ·   checking fit {done + 1}/{total}" if total else ""))
        self.match_button.setEnabled(matches > 0)

    def _checked(self) -> list[dict]:
        return [job for row, job in enumerate(getattr(self, "_visible", []))
                if self.results.item(row, 0) is not None and self.results.item(row, 0).checkState() == Qt.CheckState.Checked]

    def _selection_changed(self, *_):
        count = len(self._checked())
        self.apply_button.setText(f"Apply to selected ({count})" if count else "Apply to selected")
        self.apply_button.setEnabled(count > 0)
        self.practice_button.setEnabled(count > 0)

    def _tick_matches(self):
        self.results.blockSignals(True)
        for row, job in enumerate(self._visible):
            item = self.results.item(row, 0)
            if item is not None and item.flags() & Qt.ItemFlag.ItemIsUserCheckable and (self._fits.get(self._name(job)) or [False])[0]:
                item.setCheckState(Qt.CheckState.Checked)
        self.results.blockSignals(False)
        self._selection_changed()

    def _apply_selected(self, practice: bool):
        jobs = [{"tenant": job["tenant"], "job_id": job["job_id"], "title": job["title"], "location": job["location"],
                 "us": job["us"]} for job in self._checked()]
        if jobs and self.jobs.apply(jobs, practice=practice):
            self.set_tab("progress")

    def _apply_link(self):
        if self.link.text().strip() and self.jobs.apply_link(self.link.text()):
            self.link.clear()
            self.set_tab("progress")

    def _result_selected(self):
        row = self.results.currentRow()
        if 0 <= row < len(self._visible):
            self._fit_key = self._name(self._visible[row])
            self._show_fit(self._visible[row])

    def _show_fit(self, job: dict | None):
        """Why a role does or does not fit, line by line."""
        fit = self.jobs.fit(job) if job is not None else None
        signature = None if job is None else (self._name(job), job.get("state", ""), (fit or {}).get("evaluated_at"))
        if signature == self._fit_signature and self.fit_detail.count():
            return
        self._fit_signature = signature
        _clear(self.fit_detail)
        add = self.fit_detail.addWidget
        if job is None:
            add(label("HOW A ROLE FITS", "Eyebrow"))
            add(label("Click a role to see which of its basic qualifications you meet and how close the work is "
                      "to what you want.", "Muted", True))
            add(label("FIT shows two numbers: the share of basic qualifications you meet, then how well the work "
                      "matches what you want. A role is a match when both reach your thresholds and its degree and "
                      "experience lines are met.", "Small", True))
            self.fit_detail.addStretch()
            return
        add(label(job["employer"].upper(), "Eyebrow"))
        add(label(job["title"], "Subheading", True))
        add(label("  ·  ".join(part for part in (job["location"], "posted " + ago(job.get("posted_ts")) if job.get("posted_ts") else "") if part),
                  "Small", True))
        chips = QHBoxLayout()
        chip = label("Match" if fit and fit.get("eligible") else "Not a match" if fit else "Not scored", "StatusPill")
        set_tone(chip, "mint" if fit and fit.get("eligible") else "neutral")
        chips.addWidget(chip)
        chips.addStretch()
        chips.addWidget(button("Open posting", lambda: self._open(job["job_url"]), "QuietButton"))
        self.fit_detail.addLayout(chips)
        if not fit:
            reason = ("You have already applied to this role." if job.get("state", "") in TABS["sent"]
                      else "Senior and intern titles are not scored." if job["level"] == "senior"
                      else "Postings outside the U.S. are not scored." if not job["us"]
                      else "Rin has not scored this role yet.")
            add(label(reason, "Muted", True))
            if job["us"]:
                self.fit_detail.addLayout(_rows_of([button("Check fit now", lambda: self.jobs.score([job], again=True), "QuietButton")]))
            self.fit_detail.addStretch()
            return
        add(label(fit.get("summary", ""), "Muted", True))
        if fit.get("qualifications"):
            add(label("BASIC QUALIFICATIONS", "Eyebrow"))
        for line in fit.get("qualifications") or []:
            mark = label(("✓  " if line.get("met") else "✗  ") + line.get("text", ""), "Small", True)
            set_tone(mark, "mint" if line.get("met") else "gold")
            add(mark)
            if line.get("why"):
                why = label(line["why"], "Small", True)
                why.setContentsMargins(22, 0, 0, 3)
                add(why)
        if fit.get("interest") is not None:
            add(label("THE WORK", "Eyebrow"))
            add(label(f"{fit['interest']}% match for what you want. {fit.get('interest_why', '')}", "Small", True))
        self.fit_detail.addLayout(_rows_of([button("Check again", lambda: self.jobs.score([job], again=True), "QuietButton")]))
        self.fit_detail.addStretch()

    # ---- queue lists ------------------------------------------------------------------

    def show_row(self, row: dict):
        self._selected_key = (row["tenant"], row["job_id"])
        self.set_tab(next((tab for tab, states in TABS.items() if row["state"] in states), "needs"))

    def _show_sent(self, kind: str = ""):
        self.sent_filter.setCurrentIndex(max(0, self.sent_filter.findData(kind)))
        self.set_tab("sent")

    def _fill_queue(self):
        states = TABS[self._tab]
        sent = self._tab == "sent"
        self._rows = [row for row in self._snapshot.get("rows", []) if row["state"] in states]
        self.sent_bar.setVisible(sent)
        if self._tab == "progress":       # the job being worked on first, then oldest request
            self._rows.sort(key=lambda row: (row["state"] != "working", row["requested_at"]))
        elif sent:
            kind = self.sent_filter.currentData() or ""
            total = len(self._rows)
            if kind:
                wanted = {"ended": ("rejected", "closed")}.get(kind, (kind,))
                self._rows = [row for row in self._rows if row.get("status_kind", "") in wanted]
            self._rows.sort(key=lambda row: -(row.get("submitted_at") or row["updated_at"]))
            synced = self._snapshot.get("synced_at")
            self.sent_note.setText(("Reading your applications from the employer sites…" if self._snapshot.get("syncing") else
                                    f"{len(self._rows)} of {total}   ·   status read {ago(synced)}" if synced else
                                    f"{len(self._rows)} of {total}   ·   sign in to an employer to see its status here"))
            self.sync_button.setEnabled(not self._snapshot.get("syncing"))
        self.queue.horizontalHeaderItem(3).setText("APPLIED" if sent else "UPDATED")
        cells = []
        for row in self._rows:
            status, tone = STATE_TEXT.get(row["state"], row["state"]), STATE_TONE.get(row["state"], "neutral")
            if row["state"] == "working" and row["stage"]:
                status = row["stage"]
            elif sent and row.get("status_kind"):
                status, tone = STATUS_TEXT[row["status_kind"]], STATUS_TONE[row["status_kind"]]
            cells.append((row["title"] or f"Job {row['job_id']}", row["employer"], status, tone,
                          ago(row["submitted_at"] if sent and row["submitted_at"] else row["updated_at"])))
        selected = next((index for index, row in enumerate(self._rows)
                         if (row["tenant"], row["job_id"]) == self._selected_key), 0 if self._rows else None)
        shown = (self._tab, cells, selected)
        if shown != self._queue_shown:
            # Redraw only when something changed, so a long list keeps its scroll position between refreshes.
            self._queue_shown = shown
            self.queue.blockSignals(True)
            self.queue.setRowCount(len(self._rows))
            for index, (title, employer, status, tone, when) in enumerate(cells):
                self.queue.setItem(index, 0, _item(title))
                self.queue.setItem(index, 1, _item(employer))
                self.queue.setItem(index, 2, _item(status, tone=tone))
                self.queue.setItem(index, 3, _item(when))
            if selected is not None:
                self.queue.selectRow(selected)
            self.queue.blockSignals(False)
        self.queue.setVisible(bool(self._rows))
        self.empty.setVisible(not self._rows)
        self.empty.setText({"progress": "Nothing in progress.\nPick roles under Find jobs and Rin starts right away.",
                            "needs": "Nothing needs you.\nRin shows up here only when she cannot continue on her own.",
                            "sent": "No applications here.\nEvery application on your employer accounts appears in this list."}[self._tab])
        self._show_detail(self._rows[selected] if selected is not None else None)

    def _queue_selected(self):
        index = self.queue.currentRow()
        if 0 <= index < len(self._rows):
            self._selected_key = (self._rows[index]["tenant"], self._rows[index]["job_id"])
            self._show_detail(self._rows[index])

    # ---- detail -----------------------------------------------------------------------

    def _clear_detail(self):
        _clear(self.detail)
        self._editors = []

    def _show_detail(self, row: dict | None):
        # Rebuild only when something material changed, so answers being typed survive refreshes.
        signature = None if row is None else json.dumps(
            [row["tenant"], row["job_id"], row["state"], row["detail"], row["questions"], len(row["terms"]),
             row.get("status", "")], sort_keys=True)
        if signature == self._detail_signature:
            if row is not None and row["state"] == "working":
                self.stage_label.setText(row["stage"] or "Starting")
            return
        self._detail_signature = signature
        self._clear_detail()
        if row is None:
            self.detail.addWidget(label("Select a job to see what Rin did and what happens next.", "Muted", True))
            self.detail.addStretch()
            return
        state = row["state"]
        self.detail.addWidget(label(row["employer"].upper(), "Eyebrow"))
        self.detail.addWidget(label(row["title"] or f"Job {row['job_id']}", "Heading", True))
        if row["location"]:
            self.detail.addWidget(label(row["location"], "Small", True))
        chip_row = QHBoxLayout()
        kind = row.get("status_kind", "") if state in TABS["sent"] else ""
        chip = label(STATUS_TEXT[kind] if kind else STATE_TEXT.get(state, state), "StatusPill")
        set_tone(chip, STATUS_TONE[kind] if kind else STATE_TONE.get(state, "neutral"))
        chip_row.addWidget(chip)
        chip_row.addStretch()
        chip_row.addWidget(button("Open posting", lambda: self._open(row["job_url"]), "QuietButton"))
        self.detail.addLayout(chip_row)
        self.stage_label = label(row["stage"] or "Starting", "Subheading", True)
        if state == "working":
            self.detail.addWidget(self.stage_label)
        elif row["detail"]:
            self.detail.addWidget(label(row["detail"], "Muted" if state in TABS["sent"] else "Subheading", True))
        if row.get("confirmation"):
            self.detail.addWidget(label("Employer confirmation: " + row["confirmation"], "Small", True))
        if kind:
            self.detail.addWidget(label(f"{row['employer']} says: {row.get('status', '')}", "Subheading", True))
            if kind == "action":
                self.detail.addWidget(label("This one is waiting on you. Open your applications on the employer's site "
                                            "to see what they are asking for.", "Small", True))
            self.detail.addLayout(_rows_of([button(
                f"Open my {row['employer']} applications",
                lambda: self._open(f"{TENANTS[row['tenant']].origin}/careers/applications?domain={TENANTS[row['tenant']].domain}"),
                "ActionButton" if kind == "action" else "QuietButton")]))

        actions: list = []
        add = lambda text, callback, kind="": actions.append(button(text, callback, kind))  # noqa: E731
        if state == "needs_sign_in":
            add(f"Sign in to {row['employer']}", lambda: self.jobs.sign_in(row["tenant"]), "ActionButton")
        elif state == "needs_setup":
            add("Signing and answers", self.open_setup, "ActionButton")
        elif state == "needs_terms":
            add("Read and accept", lambda: self.open_terms(row), "ActionButton")
        elif state == "needs_answers":
            self._question_editors(row)
            if row["terms"]:
                add("Read certification text", lambda: self.open_terms(row))
            add("Save answers and continue", lambda: self._save_answers(row), "ActionButton")
        elif state == "ready":
            if row.get("screenshot"):
                add("See the filled form", lambda: self._open_file(row["screenshot"]))
            add("Apply for real", lambda: self.jobs.retry(row, practice=False), "ActionButton")
        elif state == "failed":
            add("Try again", lambda: self.jobs.retry(row), "ActionButton")
        elif state == "unconfirmed":
            add("It was sent", lambda: self.jobs.mark(row, "submitted"), "ActionButton")
            add("Not sent — try again", lambda: self.jobs.retry(row))
            add("Check my applications on the site", lambda: self._open(TENANTS[row["tenant"]].origin + "/careers/applications"), "QuietButton")
        if state in {"submitted", "ready", "unconfirmed", "failed"} and row.get("screenshot") and state != "ready":
            add("See screenshot", lambda: self._open_file(row["screenshot"]), "QuietButton")
        if actions:
            self.detail.addLayout(_rows_of(actions))
        if state not in TABS["sent"] and state != "working":
            self.detail.addLayout(_rows_of([
                button("I applied myself", lambda: self.jobs.mark(row, "applied_by_you"), "QuietButton"),
                button("Remove from list", lambda: self.jobs.cancel(row), "QuietButton")]))

        events = self.jobs.events(row)
        if events:
            self.detail.addWidget(label("WHAT RIN DID", "Eyebrow"))
            for event in events[-14:]:
                self.detail.addWidget(label(f"{ago(event['at'])}  ·  {event['message']}", "Small", True))
        self.detail.addStretch()

    def _question_editors(self, row: dict):
        for question in row["questions"]:
            self.detail.addWidget(label(question["label"], "Subheading", True))
            if question.get("reason"):
                self.detail.addWidget(label(question["reason"], "Small", True))
            if question["kind"] == "checkbox":
                editor = QCheckBox("Yes")
            elif question["kind"] == "choice" and question["options"]:
                editor = QComboBox()
                editor.addItem("Choose an answer…", None)
                for option in question["options"]:
                    editor.addItem(option, option)
            else:
                editor = QLineEdit()
                editor.setPlaceholderText("Your answer")
            self.detail.addWidget(editor)
            self._editors.append((question, editor))

    def _save_answers(self, row: dict):
        answers = {}
        for question, editor in self._editors:
            if isinstance(editor, QCheckBox):
                value = editor.isChecked()
            elif isinstance(editor, QComboBox):
                value = editor.currentData()
            else:
                value = editor.text().strip()
            if value in (None, "") and question.get("required", True):
                self._on_notice("warn", "Answer every question first.")
                return
            if value not in (None, ""):
                answers[question["label"]] = value
        if answers and self.jobs.answer(row, answers):
            self._detail_signature = None

    # ---- dialogs and links ------------------------------------------------------------

    def open_terms(self, row: dict):
        legal_name = self._snapshot.get("setup", {}).get("legal_name")
        if not legal_name:
            self.open_setup()
            return
        paragraphs = list(dict.fromkeys(text for item in self._snapshot.get("rows", [])
                                        if item["tenant"] == row["tenant"] for text in item["terms"]))
        if not paragraphs:
            return
        dialog = TermsDialog(row["employer"], legal_name, paragraphs, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.jobs.accept_terms(row["tenant"], paragraphs)

    def open_setup(self):
        SetupDialog(self.jobs, self).exec()
        self.jobs.refresh()

    @staticmethod
    def _open(url: str):
        QDesktopServices.openUrl(QUrl(url))

    @staticmethod
    def _open_file(path: str):
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))
