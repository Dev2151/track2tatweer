"""Say it, then get it back as JSON.

This fork uses Needle for one job: take the words a person spoke and return a
JSON record of those words. No tool is called, and no fact is added. The record
matches the speech one to one: the same words in the same order, nothing
summarised, nothing dropped.

    import cactus

    print(cactus.statement("i set up twelve table before the gate open"))

    {'said': 'i set up twelve table before the gate open',
     'text': 'I set up twelve table before the gate open.',
     'words': 8,
     'fixes': [],
     'changed': False,
     'verified': True}

Grammar: the base Needle 3 model keeps the words and does not rewrite them. The
Python step adds the capital letters and the full stop, and it never adds or
removes a word. A tuned ``.cact`` can rewrite the words; then the record lists
every changed word in ``fixes``.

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
    "description": "Write down the words the speaker said, word for word, with the "
                   "grammar corrected.",
    "parameters": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The words the speaker said, word for word, with "
                               "grammar, spelling and punctuation corrected.",
            },
        },
        "required": ["text"],
    },
}

SYSTEM = (
    "The user message is a spoken statement. Always call record_statement. Put the "
    "words the speaker said in text, word for word, with the grammar corrected. Do "
    "not answer the speaker. Example. Said: i fix a torn cloth with tape. "
    "Text: I fixed a torn cloth with tape."
)

# The record is asked for as a labelled turn. Needle reads a plain sentence as a
# request to act, and then calls nothing.
PROMPT = "Statement: "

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
_LONE_I = re.compile(r"\bi\b")


def words(text: str) -> list[str]:
    """The words of a text, lower case, without punctuation, in order."""
    return _PUNCTUATION.sub(" ", text.replace("\u2019", "'")).lower().split()


def tidy(text: str) -> str:
    """Add the capital letters and the full stop. It adds and removes no word.

    The base model returns the words as they were said, with a small letter at
    the start and no full stop. This step makes the record readable without
    changing any word.
    """
    text = " ".join(text.split())
    if not text:
        return text
    text = _LONE_I.sub("I", text)
    text = text[0].upper() + text[1:]
    if text[-1] not in ".!?":
        text = text[:-1] if text[-1] in ",;:" else text
        text += "."
    return text


def verify(said: str, recorded: str) -> dict:
    """Check that a record keeps the words one to one, and list the changes.

    Case and punctuation do not count as a change, because the first is the
    capital letter and the last is not a word. A different number of words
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


def _record(response: dict) -> str:
    """The text of the tool call in an engine reply.

    Needle puts a low-confidence call in ``suppressed_calls``. For this task a
    suppressed call still holds the record, so it counts as an answer.
    """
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


_agents = {}
_agents_lock = threading.Lock()


def _agent(weights=None):
    """One agent for one set of weights, kept open, as ``extract`` does."""
    from .text import Cactus

    with _agents_lock:
        agent = _agents.get(weights)
        if agent is None:
            for old in _agents.values():
                old.close()
            _agents.clear()
            agent = Cactus(tools=[STATEMENT], system=SYSTEM, weights=weights,
                           stateless=True)
            _agents[weights] = agent
        return agent


def statement(text: str | None = None, *, audio=None, language=None, keywords=None,
              weights=None, max_new_tokens: int = 256, strict: bool = True,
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
    prompt = PROMPT + said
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
        "text": tidy(wrote),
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
