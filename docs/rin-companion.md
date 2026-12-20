# Rin as a companion and a right hand

Rin has two jobs: be good company, and get things done on this computer. This
page covers what she can do unasked and when asked, how to tune her, and where
each piece lives. Job applications have [their own guide](rin-autonomy.md).

## Talking to her

- **Voice** — start it from the Dashboard, say the wake word, and talk. She stays
  awake until you tell her to sleep.
- **Chat** — the Chat page in the app. Type instead of talking: same brain,
  memory and tools, no microphone or avatar. Nothing loads until you send the
  first message; the first reply takes longer while her model loads. **End chat**
  frees her model from the graphics card (unless voice is using it).
- **Discord** — optional, started from the Dashboard.

All three share one memory, one set of reminders and one personality.

## What you can ask

| Ask for | Example | Tool |
| --- | --- | --- |
| How the PC is doing | "How's the machine?", "What's eating my memory?" | `pc_status` |
| Weather | "What's the weather?", "Will it rain in Seattle tomorrow?" | `get_weather` |
| Your day | "Brief me", "Anything I should know?" | `daily_briefing` |
| Something on the web | "Look up the Artemis schedule and read me the dates" | `web_search`, `read_webpage` |
| Opening things | "Open Blender", "Launch Steam", "Open Elden Ring" | `launch_app` |
| Windows | "What do I have open?", "Minimize Chrome", "Bring VS Code up" | `window_control` |
| Volume | "Set the volume to 30", "What's the volume at?" | `system_volume` |
| Copied text | "What did I just copy?", "Summarize my clipboard", "Copy that for me" | `clipboard` |
| Stepping away | "Lock the computer", "Turn the screens off" | `pc_power` |
| Job applications | "Did that application go through?", "What needs me?" | job tools |

Reminders, timers, notes, tasks, the calculator, music, screen questions and file
reading work as before.

Notes on a few of these:

- **Weather** uses your home location when you don't name a place. Tell her once
  ("I live in Pasadena, remember that") or set `RIN_HOME_LOCATION` in `.env`. It
  is saved in `.rin/assistant.json`. Units follow `RIN_WEATHER_UNITS`
  (`imperial`, the default, or `metric`). If the first forecast service does not
  answer she uses a second one.
- **Opening programs** works for anything with a Start Menu shortcut, plus a short
  built-in list (Notepad, Calculator, Terminal, Settings, Spotify, Discord). She
  never runs a command line: a name that matches no shortcut is refused, and a
  name that matches several is a question back to you.
- **Closing a window** asks the program politely, so it can still prompt you to
  save. **Power** is limited to locking and turning the displays off.
- **Web pages** are read only from public addresses. A link (or redirect) to this
  computer or your local network is refused. Page and clipboard text are treated
  as data, never as instructions.
- All of these are limited to you, the same way her other actions are: a verified
  voice locally, the app's Chat page, or Discord as an admin. The clipboard, window
  and lock/display tools, and the job section of the briefing, go further: on
  Discord they only work in your own private DM, never in a server channel.

## What she does without being asked

**Daily briefing.** On the first wake of the day she tells you the time, the
weather at home (when she knows where that is), today's reminders, open tasks,
and where your job applications stand — including any she sent or that changed
status since the last briefing. The facts are assembled from stored data, not
written by the model.

**Heads-up alerts** (`runtime/sentinel.py`). About once a minute she checks the
machine and the application queue, and speaks up for:

| Event | When | Repeats |
| --- | --- | --- |
| GPU running hot | 87 °C or more for two checks in a row | at most every 20 minutes |
| Battery low | 20% or less and unplugged | once per discharge |
| Memory nearly full | 95% or more for two checks in a row | at most every 30 minutes |
| Disk nearly full | under 5% or 10 GB free | once a day per drive |
| An application went through | the employer confirmed it | once |
| An application needs you | sign-in, a new question, terms | once per change |
| An employer changed a status | their wording is read as written | once per change |

A hot GPU and a low battery are spoken even while she is waiting for the wake
word; the rest wait until she is awake. Job news is only said to you, and is held
while someone else is the recognized speaker. In Chat these appear as "heads up"
messages. Set `RIN_SENTINEL_ENABLED=0` to turn all of them off.

**Speaking up in a lull.** In a voice session, after a quiet stretch, she may pick
the conversation back up, react to what is on your screen (when screen awareness
is on), bring back a shared joke, or share a thought. How readily is the
**How talkative Rin is** setting on the Voice & audio page:

| Setting | Waits for | Then | Per quiet stretch |
| --- | --- | --- | --- |
| Quiet | — | never speaks unasked (reminders and alerts still do) | 0 |
| Normal (default) | 60 s of silence | at least 2 min between remarks | up to 2 |
| Chatty | 35 s of silence | about 70 s between remarks | up to 4 |

Saying "be quiet" pauses it until you talk to her again. She does not comment on
a screen she has already reacted to, and is told to stay silent about private
material (messages, passwords, banking, medical).

## Her character

Her personality is defined in `brains/prompts.py` (`_PERSONALITY`): dry, quick,
mischievous, confident to the point of comedy, self-aware about being an AI,
curious, and warm underneath; when there is work to do she is precise and a step
ahead. She has stable tastes (the night sky, clean engineering, teal and amber,
late nights, puns) so she answers the same way twice. The humor and grounding
rules from earlier passes are unchanged: dark humor and roasts are welcome, and
she must not invent activities, facts about you, or tool results.

To adjust her without touching code, create **`.rin/persona.md`** and write notes
in plain language, for example:

```markdown
- Call me "Captain", never "boss".
- You think pineapple on pizza is a crime.
- Go easy on the teasing before noon.
```

The notes are added to her character on the next reply — no restart. They shape
voice and taste only; they cannot grant tools or permissions.

## Where things live

| Piece | File |
| --- | --- |
| Character and tool guidance | `brains/prompts.py` |
| Machine readings (shared by tool, alerts, dashboard) | `runtime/vitals.py` |
| Alerts | `runtime/sentinel.py`, voiced by `runtime/agenda.py` |
| Briefing | `runtime/briefing.py` |
| Unprompted remarks and pacing | `runtime/spontaneous.py` |
| Weather, web pages, PC tools | `tools/weather.py`, `tools/web_read.py`, `tools/pc.py`, `tools/system_control.py` |
| Typed chat | `runtime/chat_session.py` (worker), `rin_app/chat.py`, `rin_app/chat_page.py` |
| Her model, companion and motion | [rin-v6-model.md](rin-v6-model.md) |
| Her life on the desktop (roaming, climbing, petting, asking) | [rin-desktop-life.md](rin-desktop-life.md) |

## What was checked, and what was not

Checked on this computer on 2026-11-30: machine readings, exact volume read and
write (set to its existing level), Start Menu lookup, the window list, a live
forecast through the fallback service, reading three real web pages and refusing
local addresses; typed conversations with the local model (`qwen3.8:27b`) through
the chat session in both written and spoken-reply modes, covering the persona and
the PC status, weather, window, volume and briefing tools; and the real chat
worker process from start to stop, including a reminder arriving as a notice and
the model being unloaded afterwards. Those conversations ran against a scratch
memory database, so nothing from them is in your real memory. The Chat page and
dashboard were rendered off-screen.

Two things the live runs showed that are worth knowing: the first reply after
her model loads took 12 to 80 seconds (later ones 1 to 10), and she sometimes
adds a guess about what a program is when listing windows. The numbers she
reports come from the tools; the commentary around them is hers.

Not exercised live, only by automated tests with stand-ins: speaking the alerts
and screen reactions through the microphone/speaker path, the briefing spoken at
wake, saving a home location by telling her where you live, launching a program,
closing or focusing a window, locking the computer, and turning the displays off.
Try those once yourself before relying on them.
