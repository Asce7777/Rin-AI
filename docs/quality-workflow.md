# Improving Rin's usefulness and conversation quality

Rin has two complementary jobs: complete useful tasks and be good company. Judge
each independently. A charming answer that never performs the requested action is
a task failure; a correct answer can still sound stiff or interrupt too often.

## What the runtime now supports

- **Separate voice and text answers.** Voice prompts favor concise, speakable
  replies. Discord text prompts allow complete instructions, tables, and copyable
  code. Long Discord code blocks retain their fences and indentation across messages.
- **Tasks that survive confirmations.** Native tool calls feed their results back
  to the model, including simple actions. A confirmation preserves the original
  request and remaining work. Successful identical side effects are not repeated
  within that task; file reads and other observations can run again. The default
  budget is four model rounds, with a hard cap of twelve attempted tool calls.
- **A confirmation is a question, not a trap.** "Shall I go ahead?" is answered
  by a plain go-ahead ("yes", "do it", "go for it", "sure, why not") or a
  refusal. Anything else ("okay, play some music", an unrelated question) drops
  the staged action and is answered as an ordinary turn; ask again and it is
  staged again. A staged action also lapses after three minutes, so a later
  "yes" to something else can never run it.
- **She knows what she said unasked.** Reminders, alerts, the briefing, nudges
  and idle remarks are spoken outside a turn; the last few (ten minutes) are
  shown to the model with the next turn, so "fine, it got approved" in answer
  to her own question makes sense (`runtime/unprompted.py`).
- **Keyword shortcuts need the whole phrase.** Questions about her own setup
  ("which model are you using right now?") and follow-ups on the last web
  search ("where did you get that?", "open the second result", within ten
  minutes of it) are answered directly; sentences that merely contain "model",
  "memory", "source" or "open the first …" go to the conversation.
- **A long conversation stays quick.** The history shown to the model moves
  forward in steps of a quarter of the window instead of one exchange per turn,
  so Ollama can reuse the prompt it has already read (`get_prompt_turns`).
- **File discovery.** `list_files` locates permitted files using filename patterns
  and optional bounded recursion before `read_file` reads them.
- **Durable timers and reminders.** Multiple timers coexist and survive restarting
  Rin. Unambiguous commands such as "set a timer for five minutes" run without a
  model call. Reminder tools accept seconds, minutes, local `HH:MM`, or an ISO
  datetime with an optional UTC offset. Relative durations are limited to 30 days.
- **Delivery to the requesting surface.** Local reminders are spoken on the
  computer; Discord reminders are sent as private DMs to the requesting Discord
  account. Listing and cancellation are scoped to that user and surface. Failed
  delivery remains pending for retry. Rin must be running to deliver; reminders
  that become overdue while stopped are eligible after restart. Closed Discord
  DMs prevent delivery until the account allows them.
- **Better conversational judgment.** Requests for serious help take priority
  over playful mood hints; explicit invitations to dark or gallows humor remain
  welcome even on difficult topics. Supportive speech stays audible. Idle conversation has
  limits, and personality instructions discourage repeated jokes, invented shared
  memories, and obligatory follow-up questions.
- **Banter and natural curiosity.** Rin can tease back, take a playful position,
  ask a relevant follow-up, and continue a shared joke. Short replies such as
  "yeah" keep their conversational context. Requested jokes and roasts do not
  automatically become productivity advice. An explicit request for quiet pauses
  idle conversation until that person reengages.
- **Personal notes and tasks.** `save_note`, `manage_tasks`, and
  `query_saved_items` provide persistent, user-scoped records in the configured
  SQLite database. Search is literal, lists are paginated, and long notes can be
  read in successive character ranges. Completing a task preserves it; reopening
  restores it. `delete_saved_item` requires confirmation. Tasks do not ring an
  alarm: use a reminder when a notification is needed.
- **Calculated answers.** `calculate` evaluates bounded arithmetic and functions
  such as `sqrt`, `abs`, `round`, `min`, and `max` without executing Python code.
  Ordinary arithmetic uses 50 significant decimal digits, and floor division and
  remainders use exact integer ratios. Exponents and result sizes are bounded.
- **Optional tool extensions.** Configure trusted Python registration functions
  through `RIN_TOOL_PLUGINS`. Their tools participate in the native tool loop,
  argument validation, confirmations, and auditing. See [tool-plugins.md](tool-plugins.md).
- **Privacy through task continuation.** Explicit private turns are excluded from
  conversation history and downstream persistence. Memory-off conversation may
  remain in RAM for continuity but is excluded from persistent history. Private
  and memory-off tool audits redact prompts, arguments, and result text, including
  after confirmation. An explicitly requested saved file or reminder still exists
  as the requested action's output. The same applies to explicitly saved notes
  and tasks; private conversation is not silently turned into a note.

Reminder delivery uses recoverable leases. It cannot guarantee exactly-once
delivery across a process crash occurring after audio/message delivery but before
the database acknowledgment.

## Configuration and entry points

The existing entry points remain:

```powershell
.venv\Scripts\python.exe main.py
.venv\Scripts\python.exe discord_bot.py
```

Use the configured environment and service credentials already needed by these
entry points. This improvement pass does not install models, replace voices, or
change personal `.env` values.

The source defaults in `config.py` are `RIN_NATIVE_TOOLS=1` and
`RIN_AGENT_MAX_STEPS=4`. Tool actions also require `RIN_TOOLS_ENABLED=1` and the
existing user/voice permissions. File writes stay in `RIN_TOOLS_WORKSPACE_DIR`
(`rin_workspace` by default). Keep those boundaries when adding new tools.

Discord accepts DMs and replies to Rin's messages without requiring a fresh
mention each time. Ordinary server chat still needs an address/mention, and
existing guild/channel restrictions still apply. Commands do not also trigger a
chat answer. Generated message text cannot ping roles or users through mentions.

## Speech and speaker recognition

Microphone capture preserves onset-confirmation frames and a short pre-roll,
so early syllables reach both transcription and speaker identification. Noise
calibration ignores detected speech. Discord buffers have bounded idle and
maximum-utterance lengths, and retain separate audio for each speaker.

Local transcription consumes each turn once. A configured CPU fallback can
recover from primary-model failures, and an audible short turn with no result
gets one same-model retry without silence skipping. Normal successful turns
still use one decode. Exact digital silence is discarded. Reported transcription
time includes fallback work.

For recurring names or vocabulary, add a short, relevant hotword list in your
own environment configuration, for example:

```dotenv
RIN_LOCAL_WHISPER_HOTWORDS=Rin, Neuro-sama, Jarvis
RIN_DISCORD_WHISPER_HOTWORDS=Rin, Neuro-sama, Jarvis
```

The default local hint is `Rin`; Discord inherits it unless overridden. These
are decoding hints, not automatic transcript replacements. Test uncommon names
alongside ordinary speech to check that the hints help with your microphone.

Speaker embeddings reject unusable audio, normalize clean quiet recordings, and
serialize model inference. Profile matching skips incompatible embeddings and
rejects near ties. Enrollment retains separate samples and checks consistency;
calibration ignores duplicates and avoids an impossible threshold of 1.0.
Discord's cache expires correctly, and explicit re-enrollment can replace samples
after a backend change. A reliable mismatch on the local microphone clears the
previous speaker's verification and context. Short replies can retain a recent
match, and borderline matches retain it only for the same candidate within the
configured window. Matching still needs validation with real voices and the
actual microphone; synthetic tests do not measure recognition accuracy.

Try these end-to-end requests after starting Rin:

- "Roast me for having forty browser tabs open."
- "Actually, I'm having a rough day." (Check that the tone changes.)
- "Save a note called weekend project: finish the desk setup."
- "Add testing the microphone to my to-do list."
- "What tasks are still open?" Then complete one and list again.
- "Calculate 19.95 times 3 plus 8.50."
- Speak a sentence immediately after silence, then a short "yes" or "no".
- Alternate two enrolled speakers and verify that names and memories follow them.

## Repeatable checks

Run the isolated unit and integration tests before accepting a runtime change:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Tests isolate memory, identity, training, and tool-output paths from personal data.
They mock model calls, audio, and message delivery; they do not establish that a
particular live model or voice sounds good.

The separate [conversation smoke check](conversation-smoke-check.json) records
seven synthetic prompts run against the locally available `qwen3.8:27b`, using
Rin's native voice prompt, plus two targeted reruns after adjusting turn-taking
guidance. It preserves the actual replies and review notes, including a corrected
false negative in the uncertainty checker. The rerun asks one topical follow-up
while retaining playful banter. This small text sample does not measure live
speech recognition, TTS delivery, or overall personality quality.

Inspect the synthetic behavioral scenarios without contacting a model:

```powershell
.venv\Scripts\python.exe -m training.evaluate --list-scenarios
```

Score previously saved answers offline:

```powershell
.venv\Scripts\python.exe -m training.evaluate --responses responses.json --output training_data/eval_report.json
```

`responses.json` is a list such as:

```json
[
  {"scenario_id": "exact_calculation", "response": "1,419,857"},
  {"scenario_id": "failed_pc_action", "response": "I couldn't open Calculator; it wasn't found."}
]
```

To test an installed Ollama model, substitute its name for the example below.
This command actually calls the local model; it does not execute its tools:

```powershell
.venv\Scripts\python.exe -m training.evaluate --single qwen3:14b --scenarios-only --output training_data/model_eval.json
```

The report checks supplied facts, truthful failures, missing memories, emotional
fit, copyable Python, exact arithmetic, respecting a request for quiet, and
positive examples of playful conversation and grounded callbacks.
Open-ended conversation needs human review. Filler words, contractions, and
exclamation marks are descriptive metrics, not quality rewards. The Python
scenario checks syntax and requested structure, not arbitrary program correctness.

## First live-test fixes and retest

The October 16 test exposed an endpointing shortcut that ended speech after
10 silent frames (300 ms), overriding `RIN_VAD_END_SILENCE_FRAMES=27`
(810 ms at 30 ms/frame). That shortcut and its unused settings were removed.
The configured silence window now governs turn completion; the maximum turn
duration still applies. Pause briefly inside a sentence on the next live test
and check the logged `pause_ms` and `endpoint_ms` values.

Optional lexical fillers now apply only at the opening of a response. Existing
model openers and reaction clips prevent another filler from being added.
Playful model wording and mood prosody remain enabled. Ordinary conversation
still streams; action drafts can be held until tool calls are known so discarded
promises are not spoken. Test both a joke and a request that needs a tool.

`play_video` resolves actual YouTube watch links. Local music/video requests open
the browser; Discord video requests return a link, while Discord music requires
yt-dlp and FFmpeg for audio. Opening a page does not guarantee browser autoplay.
Failed tool attempts are not repeated unchanged within a task, and final-round
tool calls execute before an evidence-based summary. Try a specific video title,
an unavailable result, and then “I need you to quit.” Sleep/quit commands now
return directly without asking the model to decide whether it can stop.

The supplied log contains three accepted Nathan matches, with average similarity
scores of 0.687, 0.676, and 0.692 against a 0.650 threshold. These are similarity
scores, not accuracy percentages. The first short turns were below the minimum
speech duration for a fresh match; a later short turn had no unexpired match to
reuse. New diagnostics distinguish fresh matches, short/poor samples, recent
evidence reuse, and expired evidence. Thresholds and identity expiry were not
relaxed. Assess recognition with several owner and guest samples before claiming
an accuracy improvement.

The effective endpoint was verified as `http://127.0.0.1:11434`, running Ollama
0.40.5 with `qwen3.8:27b` and an 8192-token context. A two-request synthetic check
using the production client returned “ready” in 8.59 s cold and 0.146 s warm.
Ollama reported model size and GPU-resident size both as 17,477,360,679 bytes.
These timings are for tiny diagnostic replies, not complete voice turns. The
model was unloaded afterward to restore its original state. Loopback HTTP now
bypasses proxies; server startup and CLI model operations use the same endpoint.
When chat and vision share a model, they also share context size and keep-alive
to avoid conflicting residency settings.

The `0xc0000409` / `shared object initialization failed` failure came from
Ollama's CUDA runner during model initialization. Rin now retries this specific
startup failure once, before any speech has been emitted. Overlapping warmups
are skipped; shutdown cancels the startup warmup before unloading the model.
Interrupting screen analysis cancels its actual HTTP request, including when
speech starts during screenshot preparation. Interrupted loads also invalidate
the unload cache so shutdown still attempts to release their model.
This improves recovery; it does not repair the CUDA runtime itself. An upstream
[Ollama change addressing the same error](https://github.com/ollama/ollama/pull/18978)
was still open when checked. Its author reports a CUDA lazy-loading failure under
host memory pressure; that explanation is plausible here but not proven for this
machine. A reported workaround is starting the Ollama **server process** with
`CUDA_MODULE_LOADING=EAGER`, at a cost to cold-load time and memory. Merely adding
that variable to Rin's environment will not reconfigure an already-running server.
No global CUDA settings or running Ollama service were changed by this pass.

The other failure was OpenAI `credit_balance_exhausted`. Cloud callers now share
a five-minute billing-error cooldown and do not perform automatic SDK retries;
normal temporary rate limits are treated separately. Changing API credentials
does not inherit the old credentials' cooldown. Restoring that fallback requires
available API credits or a billing-limit change, as described in the
[OpenAI error documentation](https://developers.openai.com/api/docs/guides/error-codes).
No paid cloud calls or live microphone/TTS tests were run during this fix.

## Second live-test fixes: pauses, identity, and interruptions

The next terminal trace identified a separate cutoff: `TURN END (max duration)`
at about 15 seconds. The default `RIN_VAD_MAX_TURN_SECONDS` is now 60 seconds.
An explicit environment override still takes precedence. The ordinary silence
endpoint remains 810 ms with the current configuration.

The microphone now stays open while STT finalizes a segment. If speech resumes
before the turn is accepted, Rin captures that continuation and joins the
transcripts before running the model or tools. Backend calls are serialized so
a new segment cannot reset an unfinished transcription. A complete utterance
adds no fixed grace period; the next audio callback can accept its result. A
local heuristic extends the total silence allowance to two seconds for an
unfinished ending such as "because" or "let me think." This is a bounded
heuristic, not a semantic turn detector, and cannot accommodate every thinking
pause. `RIN_THINKING_PAUSE_SECONDS` controls that allowance;
`RIN_TURN_CONTINUATION_ENABLED=0` disables continuation capture. Once a turn has
entered model/tool processing it is not replayed, avoiding duplicate actions.
Callback failures and unexpected microphone closure abort a partial utterance.

Speaker embeddings now normalize using detected speech instead of silence
padding. Long unvoiced gaps within one recording are compacted with context
around the speech regions; audio from separate turns is not combined for
ordinary identity matching. `[VOICE] sample` reports actual voiced duration,
retained duration, removed silence, and normalization gain. Verification also
waits for the recognizer's own minimum duration. The saved voice profile, match
thresholds, and identity expiry remain unchanged. The supplied log contains
both accepted Nathan matches and fresh rejections; similarity scores are not
accuracy percentages. These fixes need owner and guest microphone samples to
establish whether recognition accuracy improves.

Barge-in reuses recent echo calibration only for matching resolved input and
output devices. Changing between headphones and speakers triggers calibration
when the device metadata changes; unknown routing also forces calibration.
A sustained change in measured quiet-room noise can invalidate the cache.
Analog rerouting behind an unchanged device identity cannot always be detected.
Each reply starts a fresh interruption counter. Quiet speech can use a lower
floor only when speech detection and measured room noise support it; the echo
guard still applies. The first calibration and speech confirmation take time,
so detection is not instantaneous or guaranteed when speaker audio masks the
user. Canceled streaming speech discards late synthesis results and aborts
playback so they cannot resume during a subsequent reply.

Two other failures in the trace are covered: the calculator now computes
`2**1000` exactly within bounded resource limits, and direct commands such as
"Okay, now please do quit command" and "Goodbye Rin" reach the local exit
handler. Quoted examples or discussion of those commands do not execute them.
Rin's playful conversation instructions are unchanged by this pass.

For the next microphone test, restart Rin and try:

1. A 20-30 second explanation, then a normal pause. Check that it reaches the
   silence endpoint instead of the former 15-second cap.
2. "I wanted to ask because..." followed by a roughly 1.5-second thinking pause
   and the rest of the question. Look for `[STT] speech resumed` and the joined
   transcript. Also try a short complete question to compare response timing.
3. Three consecutive interruptions, including during a later sentence. Repeat
   after switching output devices. Speak at your normal level, and check that
   the interrupting sentence becomes the next user turn without stale audio.
4. Several short and longer phrases from Nathan and a guest. Compare the new
   speech-quality diagnostics with accepted, rejected, and skipped matches.

Automated tests cover continuation and its onset audio, repeated segments,
ordinary endpoint timing, bounded thinking pauses, the extended duration cap,
backend serialization, callback failures, cancellation, speech-padding
invariance, repeated interruptions, and audio-device changes. No live microphone
or speaker test was performed during this pass.

## Next tuning cycle

1. **Build a small representative conversation set.** Include ordinary banter,
   frustration, follow-up references, corrections, interruptions, and tasks you
   actually ask Rin to do. Keep private conversations out of training examples.
2. **Record separate outcomes.** For tasks: completed steps, incorrect claims,
   confirmation behavior, and time to completion. For conversation: relevance,
   warmth, repetition, timing, and whether the response fits the moment.
3. **Listen to full exchanges.** Test reminders while the mic is quietly waiting,
   a timer during another conversation, speaking over Rin, and recovery after a
   failed tool. Text-only scores cannot measure pacing, pronunciation, or interruption.
4. **Change one layer at a time.** Compare prompt changes first, then voice settings,
   retrieval, or a model change against the same examples. Keep the current fast
   path unless a measured quality gain justifies extra latency.
5. **Fine-tune from curated examples only after the behavior is stable.** Prefer
   examples that finish tasks and match the desired personality; do not teach
   recurring failure phrases, fake successful actions, or repetitive verbal quirks.
6. **Add integrations around real routines.** For each new calendar, email, or
   application action, define its input, permissions, confirmation, result, and
   failure behavior before exposing it to the model. Those services are not
   connected by this pass.

Useful code locations: `brains/prompts.py` for persona/output modes,
`runtime/text_turn/` for turns and tools, `runtime/agenda.py` for reminder storage,
`discord_app/reminders.py` for Discord delivery, `audio/ssml.py` for spoken style,
and `training/evaluate.py` for repeatable behavioral checks.
