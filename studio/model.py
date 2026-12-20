"""Who writes: Rin's local model, or a cloud model with the local one as the fallback.

Both answer the same call, ``ask(root, system, prompt, schema) -> dict``, so the story
code does not care which one it got. ``Writer`` is that call with the choice from the
Studio page behind it: it tries the cloud model, and when that cannot be reached (no
key, no credit, offline) it says so in the video's history and lets the local model
write instead, so a video is never lost to a cloud hiccup.
"""
from __future__ import annotations

import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from autonomy.eightfold.match import ModelUnavailable, _model_settings, start_ollama
from studio.settings import WRITERS

__all__ = ["ModelUnavailable", "Writer", "ask", "ask_openai"]

LOAD_RETRY_SECONDS = (8, 20)


def ask(root, system: str, prompt: str, schema: dict, *, temperature: float = 0.9, timeout: float = 420.0) -> dict:
    """Rin's local model (the same Ollama model her voice uses). Raises ModelUnavailable with a plain reason."""
    try:
        host, model = _model_settings(root)
    except Exception as error:  # noqa: BLE001
        raise ModelUnavailable(f"Rin's model settings could not be read ({type(error).__name__}).") from error
    payload = {"model": model, "stream": False, "think": False, "format": schema, "keep_alive": "5m",
               "options": {"temperature": temperature, "num_ctx": 8192},
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    request = Request(host.rstrip("/") + "/api/chat", data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")

    def once() -> dict:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - Rin's own Ollama endpoint
            body = json.loads(response.read().decode("utf-8"))
        return json.loads((body.get("message") or {}).get("content") or "")
    try:
        try:
            answer = once()
        except HTTPError as error:
            if error.code < 500:
                raise
            # Ollama failed to load the model. Right after the computer starts this is usually the
            # graphics driver not being ready yet, and the next load works: wait, and try twice more.
            for wait in LOAD_RETRY_SECONDS:
                time.sleep(wait)
                try:
                    answer = once()
                    break
                except HTTPError as again:
                    if again.code < 500:
                        raise
                    error = again
            else:
                raise error
        except URLError:
            if not start_ollama(host):
                raise
            answer = once()
    except HTTPError as error:
        if error.code >= 500:
            raise ModelUnavailable(f"Ollama could not load Rin's language model just now (HTTP {error.code}), even after "
                                   "waiting and trying again. This is usually temporary: press Try again in a minute.") from error
        raise ModelUnavailable(f"Rin's language model refused the request (HTTP {error.code}). "
                               f"Check that the model '{model}' is installed in Ollama.") from error
    except Exception as error:  # noqa: BLE001
        raise ModelUnavailable(f"Rin's language model did not answer ({type(error).__name__}). "
                               "Start Ollama and try again.") from error
    if not isinstance(answer, dict):
        raise ModelUnavailable("Rin's language model gave an unreadable answer.")
    return answer


def _strict(schema):
    """The schema in the form OpenAI's structured output accepts: every object closed and fully
    required, and no item counts (the story code checks counts itself and asks again)."""
    if isinstance(schema, list):
        return [_strict(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    copy = {key: _strict(value) for key, value in schema.items() if key not in {"minItems", "maxItems"}}
    if copy.get("type") == "object":
        copy["additionalProperties"] = False
        copy["required"] = list((copy.get("properties") or {}).keys())
    return copy


def _page(url) -> str:
    """A cited address without tracking tags or the position inside the page."""
    return str(url).split("?utm_")[0].split("&utm_")[0].split("#")[0]


def _cited(response) -> list[str]:
    """The web pages a researched answer cites, in order, each once."""
    found = []
    for item in getattr(response, "output", None) or []:
        for part in getattr(item, "content", None) or []:
            for note in getattr(part, "annotations", None) or []:
                url = getattr(note, "url", None) or (note.get("url") if isinstance(note, dict) else None)
                if url and str(url).startswith("http") and _page(url) not in found:
                    found.append(_page(url))
        action = getattr(item, "action", None)             # a search step lists the pages it opened
        for source in getattr(action, "sources", None) or []:
            url = getattr(source, "url", None) or (source.get("url") if isinstance(source, dict) else None)
            if url and str(url).startswith("http") and _page(url) not in found:
                found.append(_page(url))
    return found


def ask_openai(model: str, key: str, system: str, prompt: str, schema: dict, *, client=None,
               timeout: float = 240.0, research: bool = False) -> tuple[dict, dict]:
    """One structured answer from an OpenAI model. Returns (answer, {"input", "output", "sources"}).

    With ``research`` the model may search the web before it answers, and the pages it used come back
    in "sources". A model that takes no web search or no effort level is asked again without it.
    """
    if client is None:
        from openai import OpenAI
        client = OpenAI(api_key=key, timeout=timeout, max_retries=1)
    request = {"model": model, "store": False,
               "input": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
               "text": {"format": {"type": "json_schema", "name": "answer", "strict": True, "schema": _strict(schema)}},
               "reasoning": {"effort": "medium"}}
    if research:
        request["tools"] = [{"type": "web_search"}]
        request["include"] = ["web_search_call.action.sources"]
    response = None
    for _attempt in range(4):
        try:
            response = client.responses.create(**request)
            break
        except Exception as error:  # noqa: BLE001 - drop the one thing the model said it does not take, and ask again
            said = str(error).lower()
            if getattr(error, "status_code", None) != 400:
                raise
            if "include" in request and ("include" in said or "sources" in said):
                request.pop("include")
            elif "tools" in request and ("tool" in said or "web_search" in said):
                request.pop("tools")
                request.pop("include", None)
            elif "reasoning" in request and "reasoning" in said:
                request.pop("reasoning")
            else:
                raise
    if response is None:
        raise ValueError("the model refused every form of the request")
    answer = json.loads(getattr(response, "output_text", "") or "")
    if not isinstance(answer, dict):
        raise ValueError("the model did not return an object")
    usage = getattr(response, "usage", None)
    return answer, {"input": int(getattr(usage, "input_tokens", 0) or 0),
                    "output": int(getattr(usage, "output_tokens", 0) or 0),
                    "sources": _cited(response) if "tools" in request else []}


def _why(error: Exception, key: str) -> str:
    """A short reason that is safe to show: never the key, never a request body."""
    status = getattr(error, "status_code", None)
    text = str(error).replace(key, "***") if key else str(error)
    if status == 401:
        return "OpenAI did not accept the key in .env"
    if status == 429 and any(word in text.lower() for word in ("quota", "billing", "credit")):
        return "the OpenAI account is out of credit"
    if status == 404:
        return "OpenAI does not offer that model to this account"
    return f"{type(error).__name__}" + (f", HTTP {status}" if status else "")


class Writer:
    """``ask`` with the Studio page's choice behind it. After a call, ``used`` names the model that
    answered and ``cost`` is what the cloud calls came to in dollars (0 for the local model)."""

    def __init__(self, root, choice: str, *, key: str = "", note=lambda text: None, local=ask, cloud=ask_openai):
        self.root, self.choice, self.key, self.note = root, choice or "local", key, note
        self._local, self._cloud = local, cloud
        self.used, self.cost = "", 0.0
        self.research = False        # set for an explainer: the cloud model looks the facts up first
        self.sources: list[str] = []

    @property
    def label(self) -> str:
        return (WRITERS.get(self.choice) or {}).get("label", self.choice).split(" (")[0]

    def __call__(self, root, system: str, prompt: str, schema: dict) -> dict:
        if self.choice != "local":
            try:
                if not self.key:
                    raise RuntimeError("there is no OPENAI_API_KEY in .env")
                looked_up = self.research
                answer, tokens = self._cloud(self.choice, self.key, system, prompt, schema,
                                             **({"research": True} if looked_up else {}))
                if looked_up:
                    self.sources = list(tokens.get("sources") or [])
                    self.research = False          # only the script itself is researched, not a later rewording
                price = (WRITERS.get(self.choice) or {}).get("usd_per_million")
                if price:
                    self.cost += (tokens["input"] * price[0] + tokens["output"] * price[1]) / 1_000_000
                self.used = self.label
                return answer
            except Exception as error:  # noqa: BLE001 - the local model is always the way out
                reason = str(error) if isinstance(error, RuntimeError) and not hasattr(error, "status_code") \
                    else _why(error, self.key)
                self.note(f"{self.label} could not write this one ({reason}), so Rin's local model wrote it.")
                self.choice = "local"        # and it writes the rest of this story too
        answer = self._local(root, system, prompt, schema)
        self.used = self.used or "Rin's local model"
        return answer
