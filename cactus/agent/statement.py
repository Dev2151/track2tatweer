"""Say it, then get it back as JSON.

This fork uses Needle for one job: take the words a person spoke and return a
JSON record of those words, corrected for grammar only. No tool is called, and
no fact is added. The record matches the speech one to one: the same words in
the same order, nothing summarised, nothing dropped. Every word that changes is
reported in ``fixes``.

    import cactus

    print(cactus.statement("i set up twelve table before the gate open"))

    {'said': 'i set up twelve table before the gate open',
     'text': 'I set up twelve tables before the gates opened.',
     'words': 9,
     'fixes': [{'said': 'i', 'write': 'I'},
               {'said': 'table', 'write': 'tables'},
               {'said': 'gate', 'write': 'gates'},
               {'said': 'open', 'write': 'opened'}],
     'changed': True,
     'verified': True}

Pass ``audio`` instead of text to transcribe first. The ``said`` field is then
the engine's transcript, and the record must match it one to one.

The one-to-one rule is checked in Python, not taken from the model: a record
with a different number of words raises :class:`StatementMismatchError`.
"""

from __future__ import annotations

import json
import re
import threading

from .._telemetry import track as _track

# The model sees one tool and no other. The arguments of that tool are the JSON
# record, so the engine's grammar keeps every reply well formed.
STATEMENT = {
    "name": "record_statement",
    "description": "Record the words the speaker said, in the same order, with the "
                   "grammar corrected.",
    "parameters": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The spoken words with grammar, spelling, tense and "
                               "punctuation corrected. The same words in the same order. "
                               "No new fact, no summary, no answer.",
            },
            "words": {
                "type": "integer",
                "description": "The number of words in the text.",
            },
        },
        "required": ["text", "words"],
    },
}

SYSTEM = (
    "You write down what a worker said. Return the same words in the same order. "
    "Fix grammar, spelling, tense and punctuation only. Do not add a fact, do not "
    "remove a fact, do not summarise and do not answer the speaker. Never call "
    "another tool."
)

REPAIR = (
    "That record did not keep the words. The speaker said: {said}\n"
    "You wrote: {wrote}\n"
    "Write the same words again, one to one, with the grammar corrected."
)

# A spoken proof is short. A long input is usually a mistake, not a statement.
MAX_WORDS = 400


class StatementMismatchError(ValueError):
    """The record does not match the spoken words one to one."""


_PUNCTUATION = re.compile(r"[^\w\s']", re.UNICODE)


def words(text: str) -> list[str]:
    """The words of a text, lower case, without punctuation, in order."""
    return _PUNCTUATION.sub(" ", text.replace("\u2019", "'")).lower().split()


def verify(said: str, recorded: str) -> dict:
    """Check that a record keeps the words one to one, and list the changes.

    Case and punctuation do not count as a change, because the first is the
    start of a sentence and the last is not a word. A different number of words
    raises :class:`StatementMismatchError`.
    """
    heard, written = words(said), words(recorded)
    if not heard:
        raise StatementMismatchError("there is nothing to record: the speech was empty")
    if not written:
        raise StatementMismatchError("the record is empty")
    if len(written) != len(heard):
        raise StatementMismatchError(
            f"the record has {len(written)} words but the speaker said {len(heard)}; "
            "a statement must keep every word and add none"
        )
    fixes = [{"said": before, "write": after}
             for before, after in zip(heard, written) if before != after]
    return {"words": len(heard), "fixes": fixes, "changed": bool(fixes)}


def _engine_call(said: str, wrote: str) -> dict:
    """The JSON record from one engine reply."""
    return {"said": said, "text": wrote, "words": len(words(wrote))}


_agents = {}
_agents_lock = threading.Lock()


def _agent(weights=None):
    """One agent for one set of weights, kept open, as ``extract`` does."""
    from .text import Cactus

    key = weights
    with _agents_lock:
        agent = _agents.get(key)
        if agent is None:
            for old in _agents.values():
                old.close()
            _agents.clear()
            agent = Cactus(tools=[STATEMENT], system=SYSTEM, weights=weights,
                           stateless=True)
            _agents[key] = agent
        return agent


def _record(response: dict) -> str:
    """The text of the tool call in an engine reply."""
    calls = response.get("function_calls") or response.get("suppressed_calls") or []
    if not calls:
        raise StatementMismatchError(
            "the model did not return a statement; it answered or called nothing"
        )
    arguments = calls[0].get("arguments") or {}
    text = arguments.get("text")
    if not isinstance(text, str):
        raise StatementMismatchError("the record has no text")
    return text


def statement(text: str | None = None, *, audio=None, language=None, keywords=None,
              weights=None, max_new_tokens: int = 512, strict: bool = True,
              retries: int = 1) -> dict:
    """Return the spoken words as a JSON record, with the grammar corrected.

    ``text`` is what the speech-to-text step heard. Pass ``audio`` instead to
    transcribe first; the record then matches the transcript. ``weights`` loads
    a tuned ``.cact``, otherwise the base Needle 3 model runs.

    With ``strict=True`` (the default), a record that adds or drops a word
    raises :class:`StatementMismatchError` after one repair turn. With
    ``strict=False`` the record comes back anyway, with ``verified`` false and
    the reason in ``reason``.
    """
    if (text is None) == (audio is None):
        raise ValueError("statement takes text or audio, not both and not neither")
    said = (text or "").strip()
    if said and audio is None and len(words(said)) > MAX_WORDS:
        raise ValueError(f"a statement holds up to {MAX_WORDS} words, this one has "
                         f"{len(words(said))}")

    _track("statement", {"audio": audio is not None, "tuned": weights is not None})
    agent = _agent(weights)
    prompt = said
    wrote = ""
    checked = {"words": 0, "fixes": [], "changed": False}
    error = ""
    for attempt in range(retries + 1):
        if audio is not None and attempt == 0:
            response = agent._complete("", max_new_tokens, audio=audio, language=language,
                                       keywords=keywords)
            said = (response.get("audio_text") or "").strip()
        else:
            response = agent._complete(prompt, max_new_tokens)
        wrote = _record(response)
        try:
            checked = verify(said, wrote)
            error = ""
            break
        except StatementMismatchError as exc:
            error = str(exc)
            if attempt < retries:
                # One repair turn: show the model what it changed.
                prompt = REPAIR.format(said=said, wrote=wrote)
                continue
            if strict:
                raise
            checked = {"words": len(words(wrote)), "fixes": [], "changed": False}

    record = {
        "said": said,
        "text": wrote.strip(),
        "words": checked["words"],
        "fixes": checked["fixes"],
        "changed": checked["changed"],
        "verified": not error,
    }
    if error:
        record["reason"] = error
    return record


def statement_json(text: str | None = None, **options) -> str:
    """The statement record as JSON text, ready to write to a file or a pipe."""
    return json.dumps(statement(text, **options), ensure_ascii=False, indent=2)
