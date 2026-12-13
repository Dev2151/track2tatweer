import json

import pytest

from cactus.agent.statement import (
    STATEMENT,
    StatementMismatchError,
    statement,
    statement_json,
    tidy,
    verify,
    words,
)


def test_the_schema_is_one_object_with_text():
    assert STATEMENT["name"] == "record_statement"
    assert STATEMENT["parameters"]["required"] == ["text"]
    assert set(STATEMENT["parameters"]["properties"]) == {"text"}


def test_tidy_adds_the_capital_letters_and_the_full_stop():
    assert tidy("i set up twelve tables") == "I set up twelve tables."
    assert tidy("  fixed  a cloth ") == "Fixed a cloth."


def test_tidy_adds_and_removes_no_word():
    said = "i set up twelve table before the gate open"
    assert words(tidy(said)) == words(said)


def test_tidy_keeps_a_full_stop_that_is_there():
    assert tidy("I fixed it!") == "I fixed it!"


def test_words_drop_punctuation_and_case():
    assert words("I set up  twelve tables.") == ["i", "set", "up", "twelve", "tables"]


def test_a_case_and_punctuation_fix_is_not_a_word_change():
    checked = verify("i set up twelve tables", "I set up twelve tables.")
    assert checked["changed"] is False
    assert checked["fixes"] == []
    assert checked["words"] == 5


def test_each_changed_word_is_reported():
    checked = verify("i set up twelve table", "I set up twelve tables.")
    assert checked["fixes"] == [{"said": "table", "write": "tables"}]
    assert checked["changed"] is True


def test_a_dropped_word_is_refused():
    with pytest.raises(StatementMismatchError, match="speaker said 5"):
        verify("i set up twelve tables", "I set up tables.")


def test_an_added_word_is_refused():
    with pytest.raises(StatementMismatchError):
        verify("i set up tables", "I set up twelve tables.")


def test_empty_speech_is_refused():
    with pytest.raises(StatementMismatchError):
        verify("   ", "I said nothing.")


class _FakeAgent:
    """Stands in for the engine, so the checks run with no model download."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def _complete(self, text="", max_new_tokens=512, **options):
        self.prompts.append(text)
        return self.replies.pop(0)

    def close(self):
        pass


def _reply(wrote, said=None):
    envelope = {"type": "call",
                "function_calls": [{"name": "record_statement",
                                    "arguments": {"text": wrote}}]}
    if said is not None:
        envelope["audio_text"] = said
    return envelope


@pytest.fixture
def fake(monkeypatch):
    def install(replies):
        agent = _FakeAgent(replies)
        monkeypatch.setattr("cactus.agent.statement._agent", lambda weights=None: agent)
        return agent
    return install


def test_a_copied_record_still_gets_punctuation(fake):
    fake([_reply("i set up twelve table before the gate open")])
    record = statement("i set up twelve table before the gate open")
    assert record["text"] == "I set up twelve table before the gate open."
    assert record["changed"] is False
    assert record["verified"] is True


def test_the_suppressed_call_counts_as_an_answer(fake):
    reply = _reply("i set up twelve table before the gate open")
    reply["function_calls"], reply["suppressed_calls"] = [], reply["function_calls"]
    fake([reply])
    record = statement("i set up twelve table before the gate open")
    assert record["verified"] is True


def test_a_tuned_model_may_change_the_words(fake):
    fake([_reply("I set up twelve tables before the gates opened.")])
    record = statement("i set up twelve table before the gate open")
    assert record["said"] == "i set up twelve table before the gate open"
    assert record["text"] == "I set up twelve tables before the gates opened."
    assert record["words"] == 9
    assert {tuple(fix.values()) for fix in record["fixes"]} == {
        ("table", "tables"), ("gate", "gates"), ("open", "opened")}
    assert record["changed"] is True
    assert record["verified"] is True


def test_a_rewrite_gets_one_repair_turn(fake):
    agent = fake([_reply("I set up the tables."),
                  _reply("I set up twelve tables before the gates opened.")])
    record = statement("i set up twelve table before the gate open")
    assert record["verified"] is True
    assert len(agent.prompts) == 2
    assert "did not keep the words" in agent.prompts[1]


def test_a_second_rewrite_raises(fake):
    fake([_reply("I set up the tables."), _reply("I set up the tables.")])
    with pytest.raises(StatementMismatchError, match="words"):
        statement("i set up twelve table before the gate open")


def test_loose_returns_the_rewrite_with_a_reason(fake):
    fake([_reply("I set up the tables."), _reply("I set up the tables.")])
    record = statement("i set up twelve table before the gate open", strict=False)
    assert record["verified"] is False
    assert "reason" in record
    assert record["text"] == "I set up the tables."


def test_audio_keeps_the_transcript_as_the_spoken_words(fake):
    fake([_reply("i set up twelve table", said="i set up twelve table")])
    record = statement(audio="clip.wav")
    assert record["said"] == "i set up twelve table"
    assert record["text"] == "I set up twelve table."
    assert record["verified"] is True


def test_text_with_audio_is_refused():
    with pytest.raises(ValueError):
        statement("hello", audio="clip.wav")


def test_empty_call_is_refused():
    with pytest.raises(ValueError):
        statement()


def test_a_long_input_is_refused():
    with pytest.raises(ValueError, match="up to 400 words"):
        statement("word " * 401)


def test_the_record_is_json_text(fake):
    fake([_reply("I set up twelve tables before the gates opened.")])
    loaded = json.loads(statement_json("i set up twelve table before the gate open"))
    assert loaded["verified"] is True
    assert loaded["text"].endswith("opened.")
