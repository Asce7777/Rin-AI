# discord_app/games.py
"""Text-channel mini-games: trivia, would-you-rather, and 20 questions.

Classic group-engagement features (the Neuro-sama playbook). All games are
LLM-driven via the local model — no question banks to maintain — with one
lightweight state dict per channel.

Commands:
  !trivia            — Rin asks a trivia question; answer with !answer <guess>
  !wyr               — Rin poses a would-you-rather
  !20q               — Rin thinks of something; probe with !q <yes/no question>,
                       guess with !guess <thing>, give up with !20q quit
"""
from __future__ import annotations

import asyncio
import re
from typing import Any, Callable, Dict

from discord.ext import commands

from runtime.text_utils import safe_json_loads

_TRIVIA_PROMPT = (
    "You are Rin, hosting casual trivia with friends. Write ONE trivia "
    "question of medium difficulty on any fun topic (games, science, music, "
    "movies, history, internet culture). Respond with ONLY valid JSON: "
    '{"q": "<question>", "a": "<short answer>"}'
)

_JUDGE_PROMPT = (
    "You are judging a trivia answer. Question: {q}\n"
    "Correct answer: {a}\nPlayer's answer: {guess}\n"
    "Is the player's answer correct (allow minor spelling/wording "
    "differences)? Reply with ONLY 'yes' or 'no'."
)

_WYR_PROMPT = (
    "You are Rin, playing would-you-rather with friends. Write ONE fun, "
    "creative would-you-rather question (one sentence, starting with "
    "'Would you rather'). No commentary, just the question."
)

_SECRET_PROMPT = (
    "Pick ONE common, concrete thing for a game of 20 questions (an animal, "
    "object, food, place, or famous character). Respond with ONLY the thing "
    "itself, 1-3 words, no punctuation."
)

_TWENTYQ_ANSWER_PROMPT = (
    "You are Rin playing 20 questions. The secret thing is: {secret}\n"
    "The player asked: {question}\n"
    "Answer with ONLY one of: 'yes', 'no', 'sort of', or 'doesn't apply'. "
    "Never reveal the secret."
)

_TWENTYQ_GUESS_PROMPT = (
    "In a game of 20 questions the secret thing is: {secret}\n"
    "The player guessed: {guess}\n"
    "Do they mean the same thing? Reply with ONLY 'yes' or 'no'."
)


def _is_yes(text: str) -> bool:
    return bool(re.match(r"\s*yes\b", (text or "").strip(), re.IGNORECASE))


def register_game_commands(bot: commands.Bot, *, call_llm: Callable) -> None:
    """Attach mini-game commands to ``bot``.

    ``call_llm(user_text, system_prompt, meta) -> str`` — the standard brain
    caller signature (the local model is plenty for party games).
    """
    # channel_id -> {"trivia": {...}|None, "twentyq": {...}|None}
    games: Dict[int, Dict[str, Any]] = {}

    def _chan(ctx: commands.Context) -> Dict[str, Any]:
        return games.setdefault(ctx.channel.id, {"trivia": None, "twentyq": None})

    async def _llm(user_text: str, system_prompt: str) -> str:
        return await asyncio.to_thread(call_llm, user_text, system_prompt, {})

    @bot.command(name="trivia")
    async def trivia(ctx: commands.Context):
        state = _chan(ctx)
        try:
            raw = await _llm("Give me one trivia question.", _TRIVIA_PROMPT)
            data = safe_json_loads(raw) or {}
            q, a = str(data.get("q", "")).strip(), str(data.get("a", "")).strip()
            if not q or not a:
                raise ValueError(f"bad trivia JSON: {raw[:120]}")
        except Exception as e:
            print(f"[GAMES] trivia generation failed: {e}")
            await ctx.send("Hmm, my trivia brain glitched. Try again?")
            return
        state["trivia"] = {"q": q, "a": a, "attempts": 0}
        await ctx.send(f"Trivia time! {q}\n*(answer with `!answer <your guess>`)*")

    @bot.command(name="answer")
    async def answer(ctx: commands.Context, *, guess: str = ""):
        state = _chan(ctx)
        trivia_state = state.get("trivia")
        if not trivia_state:
            await ctx.send("No trivia question is live — start one with `!trivia`.")
            return
        if not guess.strip():
            await ctx.send("Answer what? `!answer <your guess>`")
            return
        try:
            verdict = await _llm(
                "Judge this.",
                _JUDGE_PROMPT.format(q=trivia_state["q"], a=trivia_state["a"], guess=guess),
            )
        except Exception as e:
            print(f"[GAMES] trivia judge failed: {e}")
            await ctx.send("I lost my judge's notes, try that again.")
            return
        if _is_yes(verdict):
            state["trivia"] = None
            await ctx.send(f"Correct, {ctx.author.display_name}! It was **{trivia_state['a']}**. Nice one.")
            return
        trivia_state["attempts"] += 1
        if trivia_state["attempts"] >= 3:
            state["trivia"] = None
            await ctx.send(f"Nope — it was **{trivia_state['a']}**. Better luck next round!")
        else:
            await ctx.send("Nope, not it. Try again!")

    @bot.command(name="wyr")
    async def wyr(ctx: commands.Context):
        try:
            q = (await _llm("Give me one would-you-rather.", _WYR_PROMPT)).strip()
        except Exception as e:
            print(f"[GAMES] wyr failed: {e}")
            await ctx.send("My imagination stalled, ask me again.")
            return
        await ctx.send(q or "Would you rather... hm, I had one and lost it. Run that again?")

    @bot.command(name="20q")
    async def twentyq(ctx: commands.Context, *, arg: str = ""):
        state = _chan(ctx)
        if arg.strip().lower() in ("quit", "stop", "giveup", "give up"):
            tq = state.get("twentyq")
            state["twentyq"] = None
            if tq:
                await ctx.send(f"Fine — it was **{tq['secret']}**. I win by forfeit!")
            else:
                await ctx.send("We weren't playing, but sure.")
            return
        try:
            secret = (await _llm("Pick the secret.", _SECRET_PROMPT)).strip().strip(".\"'").lower()
            if not secret or len(secret.split()) > 4:
                raise ValueError(f"bad secret: {secret!r}")
        except Exception as e:
            print(f"[GAMES] 20q secret failed: {e}")
            await ctx.send("I couldn't think of anything... embarrassing. Try again?")
            return
        state["twentyq"] = {"secret": secret, "questions": 0}
        await ctx.send(
            "Alright, I'm thinking of something! You get 20 yes/no questions "
            "(`!q <question>`) — guess with `!guess <thing>`."
        )

    @bot.command(name="q")
    async def question(ctx: commands.Context, *, question_text: str = ""):
        state = _chan(ctx)
        tq = state.get("twentyq")
        if not tq:
            await ctx.send("No 20 questions game running — start one with `!20q`.")
            return
        if not question_text.strip():
            await ctx.send("Ask me a yes/no question: `!q <question>`")
            return
        try:
            reply = (await _llm(
                "Answer the question.",
                _TWENTYQ_ANSWER_PROMPT.format(secret=tq["secret"], question=question_text),
            )).strip().rstrip(".").lower()
        except Exception as e:
            print(f"[GAMES] 20q answer failed: {e}")
            await ctx.send("Hm, brain fog. Ask that again.")
            return
        if reply not in ("yes", "no", "sort of", "doesn't apply"):
            reply = "doesn't apply"
        tq["questions"] += 1
        left = 20 - tq["questions"]
        if left <= 0:
            state["twentyq"] = None
            await ctx.send(f"{reply.capitalize()}. And that's 20 — I win! It was **{tq['secret']}**.")
        else:
            await ctx.send(f"{reply.capitalize()}. ({left} questions left)")

    @bot.command(name="guess")
    async def guess(ctx: commands.Context, *, guess_text: str = ""):
        state = _chan(ctx)
        tq = state.get("twentyq")
        if not tq:
            await ctx.send("No 20 questions game running — start one with `!20q`.")
            return
        if not guess_text.strip():
            await ctx.send("Guess what? `!guess <thing>`")
            return
        try:
            verdict = await _llm(
                "Judge the guess.",
                _TWENTYQ_GUESS_PROMPT.format(secret=tq["secret"], guess=guess_text),
            )
        except Exception as e:
            print(f"[GAMES] 20q guess failed: {e}")
            await ctx.send("Wait, what was I thinking of again... ask me once more.")
            return
        if _is_yes(verdict):
            state["twentyq"] = None
            await ctx.send(f"You got it, {ctx.author.display_name}! It was **{tq['secret']}**. Well played.")
        else:
            tq["questions"] += 1
            left = 20 - tq["questions"]
            if left <= 0:
                state["twentyq"] = None
                await ctx.send(f"Nope — and that's your 20! It was **{tq['secret']}**. Victory is mine.")
            else:
                await ctx.send(f"Nope, that's not it. ({left} questions left)")
