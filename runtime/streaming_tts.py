# runtime/streaming_tts.py
"""Shared streaming LLM-to-TTS pipeline.

Provides a reusable sentence-streaming callback that synthesizes and
queues TTS audio as the LLM generates text, reducing perceived latency
by overlapping generation with speech.

The key design: TTS synthesis runs in a *separate* background thread so
it never blocks the LLM token streaming loop.  The callback merely
enqueues raw text; the synthesis worker picks it up, calls Azure TTS,
and puts the resulting WAV path on the audio playback queue.

Pipeline:
  LLM stream → on_sentence(text) → synthesis_queue → [synth worker] → audio_queue → [playback worker]

Used by both main.py (CLI) and discord_bot.py.
"""
from __future__ import annotations

import os
import queue
import re
import threading
from dataclasses import dataclass
from typing import Callable, List, Optional


@dataclass
class StreamingTTSConfig:
    """Configuration for the streaming TTS pipeline."""
    enable_speech_effects: bool = False
    enable_reactions: bool = False
    mood_energy: float = 0.5
    mood_valence: float = 0.0
    tone_name: str = "NEUTRAL"
    drain_timeout_s: float = 120.0
    avatar_reactions: bool = False  # enabled only by local speaker playback


_ACTION_RE = re.compile(r"ACTION:\w+\b.*$", re.MULTILINE | re.IGNORECASE)

_SYNTH_SENTINEL = object()


class StreamingSentenceCallback:
    """Callback for sentence-level streaming from the LLM.

    As each sentence completes during LLM token streaming, this class:
    1. Strips ACTION lines so they aren't spoken
    2. Enqueues the text for background synthesis (non-blocking)

    A dedicated synthesis worker thread then:
    3. Optionally adds one opening interjection, keeping continuation text intact
    4. Submits TTS synthesis to a small thread pool for parallel prefetch
    5. Collects results in-order and queues audio WAV paths for playback

    The thread pool allows sentence N+1 to begin synthesizing while sentence N
    is still in TTS, eliminating the inter-sentence gap.  Playback order is
    preserved by collecting futures sequentially.

    Usage::

        cb = StreamingSentenceCallback(
            synthesize_fn=my_tts_fn,
            audio_queue=my_queue,
            config=StreamingTTSConfig(...),
        )
        full_reply = call_local_stream(text, prompt, meta, on_sentence=cb)
        cb.finish()  # wait for remaining synthesis to complete
    """

    # One extra in-flight synth so a short clip finishing early still has
    # the next WAV ready. Azure handles 3 concurrent requests easily.
    PREFETCH_WORKERS: int = 3

    def __init__(
        self,
        *,
        synthesize_fn: Callable[[str, Optional[str]], Optional[str]],
        audio_queue: queue.Queue,
        config: StreamingTTSConfig,
        cancel_flag: Optional[Callable[[], bool]] = None,
    ):
        """
        Args:
            synthesize_fn: fn(text, tone_name) -> wav_path or None
            audio_queue: Queue to put wav paths onto for playback
            config: Speech effect and mood configuration
            cancel_flag: Optional callable returning True if cancelled
        """
        self._synthesize = synthesize_fn
        self._audio_queue = audio_queue
        self._config = config
        self._cancel_check = cancel_flag or (lambda: False)
        self._cancelled = threading.Event()
        self._state_lock = threading.Lock()
        self._finished = False
        self._sentence_count = 0
        self._reaction_played = False
        self.synthesis_failures = 0
        self.clips_queued = 0           # clips that actually reached playback
        self.drain_timed_out = False
        self.sentences: List[str] = []

        self._synth_queue: queue.Queue = queue.Queue()
        self._synth_thread = threading.Thread(
            target=self._synthesis_worker, daemon=True,
        )
        self._synth_thread.start()

    # ------------------------------------------------------------------
    # Called from the LLM streaming thread — must be fast / non-blocking
    # ------------------------------------------------------------------

    def __call__(self, sentence: str) -> None:
        """Called by the LLM streaming layer for each completed sentence."""
        if self._cancel():
            return
        spoken = _ACTION_RE.sub("", sentence).strip()
        if not spoken:
            return
        # The model likes to hand the turn back with "what's on your mind?".
        # Drop that when the reply already said something — a lone closer is
        # kept, because saying nothing is worse.
        try:
            from runtime.conversation_manager import is_stock_closer, strip_trailing_stock_closer
            spoken = strip_trailing_stock_closer(spoken)
            if spoken and is_stock_closer(spoken) and self._sentence_count > 0:
                print("[SPEECH] dropped stock closer")
                return
        except Exception:
            pass
        if not spoken:
            return
        with self._state_lock:
            if self._finished or self._cancel():
                return
            self._sentence_count += 1
            self.sentences.append(spoken)
            # Enqueue for background synthesis — returns immediately.
            self._synth_queue.put(spoken)

    def _cancel(self) -> bool:
        # External flags (notably Discord's shared speaking state) may reset
        # for the next reply. Cancellation of this response must stay latched.
        if not self._cancelled.is_set() and self._cancel_check():
            self._cancelled.set()
        return self._cancelled.is_set()

    def _put_audio(self, wav_path: str) -> bool:
        with self._state_lock:
            if self._cancel():
                return False
            self._audio_queue.put(wav_path)
            self.clips_queued += 1
            return True

    @staticmethod
    def _discard_wav(wav_path: Optional[str]) -> None:
        if not wav_path:
            return
        from audio.visemes import forget
        forget(wav_path)
        from audio.reactions import is_reaction_clip
        if not is_reaction_clip(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Background synthesis worker with parallel prefetch
    # ------------------------------------------------------------------

    def _synthesis_worker(self) -> None:
        """Runs in a daemon thread.  Pulls text from the synth queue,
        applies speech effects, submits TTS to a thread pool for parallel
        prefetch, and pushes WAV paths onto the audio playback queue.

        Playback ordering is preserved: we submit up to PREFETCH_WORKERS
        concurrent TTS calls, but always collect and enqueue results in
        the original sentence order via a list of futures."""
        from concurrent.futures import Future, ThreadPoolExecutor, wait

        sentence_idx = 0
        pending_futures: List[Future] = []

        def _enqueue_result(f: Future) -> None:
            try:
                wav_path = f.result()
                if not wav_path and not self._cancel():
                    self.synthesis_failures += 1
                    print("[STREAM] TTS chunk produced no audio; terminal reply is still available")
                if wav_path and not self._put_audio(wav_path):
                    self._discard_wav(wav_path)
            except Exception as e:
                if not self._cancel():
                    self.synthesis_failures += 1
                    print(f"[STREAM] synthesis error: {e}")

        def _discard_result(f: Future) -> None:
            if not f.cancelled():
                try:
                    self._discard_wav(f.result())
                except Exception:
                    pass

        def _drain_ready_futures() -> None:
            """Pop completed futures from the front and enqueue their WAVs."""
            while pending_futures and pending_futures[0].done():
                _enqueue_result(pending_futures.pop(0))

        pool = ThreadPoolExecutor(max_workers=self.PREFETCH_WORKERS)
        try:
            while not self._cancel():
                _drain_ready_futures()
                # Bound prefetch itself, not just the number of worker threads.
                # A long reply must not schedule dozens of obsolete TTS calls.
                if len(pending_futures) >= self.PREFETCH_WORKERS:
                    wait([pending_futures[0]], timeout=0.05)
                    continue

                try:
                    item = self._synth_queue.get(timeout=0.05)
                except queue.Empty:
                    if self._cancel():
                        break
                    # Wake as soon as the next clip is ready instead of
                    # sitting on the 50 ms poll while playback runs dry.
                    if pending_futures:
                        wait([pending_futures[0]], timeout=0.05)
                    continue

                if item is _SYNTH_SENTINEL:
                    break

                if self._cancel():
                    break

                spoken: str = item
                # Clean before choosing the opener: an emoji-only chunk must
                # not consume it, and Markdown must not hide an existing "hmm".
                from runtime.speech_effects import can_add_filler, clean_for_speech
                spoken = clean_for_speech(spoken)
                if not spoken:
                    continue
                sentence_idx += 1
                if sentence_idx == 1 and self._config.avatar_reactions:
                    from avatar.runtime import react_to_reply
                    react_to_reply(spoken, mood_energy=self._config.mood_energy, mood_valence=self._config.mood_valence)

                # CLI parity: try a reaction sound *concurrently* with the
                # first sentence's TTS synth (audit cli_parity_features +
                # §4 audio/reactions wiring). The reaction plays during
                # the gap that already exists while Azure synthesizes the
                # first sentence, so it's effectively zero-latency vs the
                # old "block on first reaction then start synth" behavior.
                # ``enable_reactions=False`` disables the hook entirely.
                if (
                    self._config.enable_reactions
                    and not self._reaction_played
                    and sentence_idx == 1
                    and can_add_filler(spoken)
                ):
                    try:
                        from runtime.conversation_manager import EmotionalTone
                        from audio.reactions import get_reaction_sound
                        tone = EmotionalTone[self._config.tone_name]
                        reaction_wav = get_reaction_sound(tone)
                        if reaction_wav and self._put_audio(reaction_wav):
                            self._reaction_played = True
                    except Exception:
                        pass

                # A streamed chunk can be a continuation of the same sentence.
                # Only the response opening may gain an interjection, and a
                # cached reaction already fills that role when one was queued.
                if self._config.enable_speech_effects:
                    try:
                        from runtime.speech_effects import apply_speech_effects
                        spoken = apply_speech_effects(
                            spoken,
                            mood_energy=self._config.mood_energy,
                            mood_valence=self._config.mood_valence,
                            tone_name=self._config.tone_name,
                            allow_filler=sentence_idx == 1 and not self._reaction_played,
                        )
                    except Exception:
                        pass

                if self._cancel():
                    break

                # Submit TTS to the thread pool — this returns immediately,
                # allowing us to start the next sentence's TTS while this
                # one is still in-flight (parallel prefetch).
                tone_name = self._config.tone_name
                fut = pool.submit(self._synthesize, spoken, tone_name)
                pending_futures.append(fut)

            # Normal completion still preserves sentence order. Polling also
            # lets barge-in interrupt this final drain while Azure is in flight.
            while pending_futures and not self._cancel():
                _drain_ready_futures()
                if pending_futures:
                    wait([pending_futures[0]], timeout=0.05)
        finally:
            # Azure calls already running cannot be forcibly cancelled. Never
            # make the user's next turn wait for them; delete their late WAVs.
            for f in pending_futures:
                f.add_done_callback(_discard_result)
                f.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            while True:
                try:
                    self._synth_queue.get_nowait()
                except queue.Empty:
                    break

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def cancel(self) -> None:
        """Permanently discard this reply, including late synthesis results."""
        with self._state_lock:
            self._cancelled.set()
            if not self._finished:
                self._finished = True
                self._synth_queue.put(_SYNTH_SENTINEL)

    def finish(self) -> None:
        """Finish queued speech, or promptly detach cancelled synthesis."""
        with self._state_lock:
            if not self._finished:
                self._finished = True
                self._synth_queue.put(_SYNTH_SENTINEL)
        self._synth_thread.join(timeout=0.5 if self._cancel() else self._config.drain_timeout_s)
        if self._synth_thread.is_alive():
            if not self._cancel():
                self.drain_timed_out = True
                print(f"[STREAM] TTS drain timed out after {self._config.drain_timeout_s:g}s; remaining audio cancelled")
            self.cancel()
            self._synth_thread.join(timeout=0.5)

    @property
    def sentence_count(self) -> int:
        return self._sentence_count


def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences for post-hoc TTS when streaming isn't available.

    Handles common abbreviations and edge cases to avoid mid-sentence splits.
    """
    if not text:
        return []
    from brains.stream_split import pop_sentences

    # Share the live streamer's rules: initials, Unicode quotes and list
    # markers must sound the same when a reply takes the fallback path.
    sentences, tail = pop_sentences(text.strip() + " ")
    if tail.strip():
        sentences.append(tail.strip())
    return sentences


def split_into_sentence_chunks(
    text: str,
    *,
    short_keep_min_chars: int = 80,
    group_max_chars: int = 120,
) -> List[str]:
    """Split *text* into sentence-sized chunks for streaming TTS.

    Unlike `split_into_sentences`, this variant groups very short sentences
    so we don't issue a full Azure TTS round-trip for every 2-word fragment.
    It is the abbreviation-aware replacement for the copy-pasted helper
    that lived in `discord_bot.py`.

    - If *text* is shorter than *short_keep_min_chars*, the whole text is
      returned as a single chunk.
    - Sentences are concatenated (separated by a single space) until the
      running chunk would exceed *group_max_chars*; then the next sentence
      starts a new chunk.
    """
    if not text or not text.strip():
        return []
    stripped = text.strip()
    if len(stripped) <= short_keep_min_chars:
        return [stripped]

    sentences = split_into_sentences(stripped)
    if len(sentences) <= 1:
        return [stripped]

    chunks: List[str] = []
    current = ""
    for s in sentences:
        if not s:
            continue
        if current and len(current) + len(s) + 1 > group_max_chars:
            chunks.append(current.strip())
            current = s
        else:
            current = (current + " " + s).strip() if current else s
    if current.strip():
        chunks.append(current.strip())
    return chunks if chunks else [stripped]
