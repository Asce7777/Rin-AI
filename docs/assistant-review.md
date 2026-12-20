# Rin assistant review

Rin already has much of the foundation for a Jarvis style companion: native tool
calling, confirmations that preserve tasks, durable reminders, personal memory,
speaker identification, streamed speech, interruptions, and group conversation.
The most useful next gains are consistency, delivery timing, and feedback from
real conversations. More persona instructions alone will not establish those.

## Improvements in this pass

| Area | Problem | Result |
| --- | --- | --- |
| Tone across voice and text | A shared runtime state could carry a voice utterance's cached tone into a later text turn. | Each text turn derives its tone while holding the turn lock, then restores the outer context even on failure. |
| Emotional interpretation | Denied feelings such as "I'm not sad" still matched negative keywords. Curly apostrophes also missed some contractions. | Explicitly negated negative cues are masked before scoring; actual distress such as "I'm not okay" and "not only sad" remains visible. |
| Thinking time | Any occurrence of "wait", "um", or "hmm" could claim extra quiet time. | Explicit pause requests and standalone hesitation still work; "I can't wait to try it" and questions about waiting do not claim thinking time. |
| Speech boundaries | Live and fallback speech used different sentence splitters. | Both use the same rules for initials, abbreviations, numbered items, newlines, ellipses, and Unicode closing quotes. |
| Shared memories | A blanket negative-tone veto would exclude gallows humor and shared jokes about frustrating situations. | Laughter and playful cues can qualify moments even with a negative tone; private turns remain excluded. |
| Persona grounding | Tone hints could encourage unnecessary reassurance. | The personality prompt treats tone guesses as fallible and prioritizes the user's meaning. |

These changes preserve the existing playful personality. They do not add another
model request to the conversational path or change personal environment settings.

Rin's conversational style permits dark humor, profanity, sarcasm, sharp roasts,
and the group's established inside jokes. Explicit requests for gallows humor
take priority over isolated negative keywords. Requests to stop joking still
change the tone. PC permissions, action confirmations, and truthful reporting of
tool results remain separate from her conversational style.

## Review scope and verification

The source inventory covered all Python packages and entry points, with syntax
compilation across 201 Python files at the start of the pass. Focused code review
traced the brain and tool loop, memory and persistence, conversation and mood,
speech capture and synthesis, Discord adapters, training workflow, and existing
robot scaffold. Local credentials, personal databases, recordings, model weights,
and generated artifacts were not treated as source code or training input.

The starting code passed 1,017 tests; the current suite passes all 1,066 tests.
Regression coverage added here exercises
the actual context builder, tone interpretation, pause bookkeeping, speech
segmentation, and moment storage. These are automated behavior checks; live
microphone recognition, the selected model's personality, and perceived voice
quality still require listening tests.

## Most valuable next work

1. **Measure what the user hears.** Track end of user speech, final transcript,
   first model text, first synthesized audio, and actual playback onset. Report
   typical and slow turns separately for chat and tools. Token arrival alone
   cannot explain an awkward spoken pause.
2. **Record delivery accurately.** The current turn pipeline writes the generated
   answer to history before playback finishes. After an interruption, some of
   that answer may never have been heard. Add a delivery record tied to the turn
   and audio chunks so follow-ups and training can distinguish generated speech
   from delivered speech. Preserve executed tool results independently.
3. **Cancel obsolete inference.** Speech synthesis already latches cancellation,
   and screen analysis can cancel its HTTP request. Carry cancellation through
   the foreground model and tool loop too, with separate handling for actions
   already completed. This should be measured on the actual local model before
   claiming a responsiveness gain.
4. **Curate a small preference set.** Keep examples of Rin being funny, curious,
   useful, uncertain, and supportive, plus examples you disliked with the reason.
   Evaluate the same scenarios before changing prompts, sampling, or fine-tuning.
   Automatically saved conversations include mistakes and should not all become
   positive training examples.

The mood detector remains a lightweight word heuristic. It does not understand
sarcasm, every quotation, or the difference between all fictional and personal
contexts. Its instructions should remain soft hints. A separate emotion model
would need evidence of a worthwhile accuracy gain to justify its latency and
resource use.

## Listening checks

After starting the usual entry point, try these transitions:

- Banter by voice, then send a serious Discord text request, and reverse them.
- Say "I'm not sad, I'm excited!", followed by "Actually, I'm not okay."
- Say "I can't wait to try it", then explicitly ask "Give me a second."
- Ask Rin to read a short answer containing a name with initials and quoted speech.
- Joke about the same topic twice, interrupt a long reply, then ask a follow-up.
  Check whether she assumes you heard the rest of the interrupted explanation.

See [the avatar feasibility proposal](virtual-body-feasibility.md) for an
expressive body that can build on this runtime without making speech wait for
animation.
