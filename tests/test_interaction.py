"""
Tests for the dialogue format, its store, and the answering path.

The format's whole job is to teach behaviour, so the tests that matter most
are the ones proving malformed input is *rejected* rather than half-learned.
An `<ASK>` with no `<RESPONSE>` silently teaches the model that questions
sometimes go unanswered, and no amount of staring at weights will show you
that later -- so every rejection path is asserted here, along with the line
number it reports, because an error nobody can locate gets ignored.
"""
import pytest

import pattern_learner.config as config
from pattern_learner.interaction import store
from pattern_learner.interaction.format import (
    ACTION,
    ASK,
    END_TURN_TOKEN,
    RESPONSE,
    RESULT,
    ROLE_TOKENS,
    THINK,
    Conversation,
    DialogueError,
    Turn,
    parse_dialogue,
    serialize_all,
    serialize_for_training,
)


def parse(text: str) -> list[Conversation]:
    return list(parse_dialogue(text))


# --- happy paths ------------------------------------------------------------

def test_minimal_conversation():
    convs = parse("<ASK> What is water?\n<RESPONSE> Water is H2O.\n<END>\n")
    assert len(convs) == 1
    assert convs[0].roles() == [ASK, RESPONSE]
    assert convs[0].turns[0].text == "What is water?"
    assert convs[0].turns[1].text == "Water is H2O."


def test_full_tag_repertoire():
    convs = parse(
        "<CONTEXT> Everyday science.\n"
        "<ASK> How hot is boiling water?\n"
        "<THINK> Keep it simple.\n"
        "<ACTION> lookup(topic=\"water\")\n"
        "<RESULT> 100 degrees Celsius.\n"
        "<RESPONSE> It boils at 100 degrees Celsius.\n"
        "<END>\n"
    )
    assert convs[0].context == "Everyday science."
    assert convs[0].roles() == [ASK, THINK, ACTION, RESULT, RESPONSE]


def test_multi_turn_conversation():
    convs = parse(
        "<ASK> Hello.\n<RESPONSE> Hello.\n"
        "<ASK> What can you do?\n<RESPONSE> I answer questions.\n<END>\n"
    )
    assert len(convs) == 1
    assert convs[0].roles() == [ASK, RESPONSE, ASK, RESPONSE]
    assert convs[0].exchanges() == [
        ("Hello.", "Hello."),
        ("What can you do?", "I answer questions."),
    ]


def test_multi_line_bodies_are_joined():
    convs = parse(
        "<ASK> Why does it rain?\n"
        "<RESPONSE> The sun heats the water.\n"
        "It rises into the air and cools.\n"
        "Then it falls as rain.\n"
        "<END>\n"
    )
    body = convs[0].turns[1].text
    assert body.startswith("The sun heats the water.")
    assert "falls as rain." in body
    assert len(body.splitlines()) == 3


def test_several_conversations_in_one_file():
    convs = parse(
        "<ASK> A?\n<RESPONSE> Yes.\n<END>\n\n"
        "<ASK> B?\n<RESPONSE> No.\n<END>\n"
    )
    assert len(convs) == 2


def test_eof_closes_an_open_conversation():
    """A trailing <END> is optional as long as the file ends on a reply."""
    convs = parse("<ASK> A?\n<RESPONSE> Yes.\n")
    assert len(convs) == 1
    assert convs[0].roles() == [ASK, RESPONSE]


def test_repeated_actions_before_a_response():
    convs = parse(
        "<ASK> Do two things.\n"
        "<ACTION> first()\n<RESULT> ok\n"
        "<ACTION> second()\n<RESULT> ok\n"
        "<RESPONSE> Both are done.\n<END>\n"
    )
    assert convs[0].actions() == ["first()", "second()"]


# --- rejection paths --------------------------------------------------------

def test_ask_without_response_is_rejected():
    """The most important rejection: this would teach the model that a
    question does not require an answer."""
    with pytest.raises(DialogueError) as exc:
        parse("<ASK> What is water?\n")
    assert "must end with a <RESPONSE>" in str(exc.value)


def test_response_without_ask_is_rejected():
    with pytest.raises(DialogueError) as exc:
        parse("<RESPONSE> Out of nowhere.\n")
    assert exc.value.line_no == 1


def test_result_without_action_is_rejected():
    with pytest.raises(DialogueError) as exc:
        parse("<ASK> A?\n<RESULT> stray\n<RESPONSE> B.\n<END>\n")
    assert exc.value.line_no == 2
    assert "<RESULT> must follow an <ACTION>" in str(exc.value)


def test_context_after_ask_is_rejected():
    with pytest.raises(DialogueError) as exc:
        parse("<ASK> A?\n<CONTEXT> too late\n<RESPONSE> B.\n<END>\n")
    assert exc.value.line_no == 2


def test_two_asks_in_a_row_is_rejected():
    with pytest.raises(DialogueError) as exc:
        parse("<ASK> A?\n<ASK> B?\n<RESPONSE> C.\n<END>\n")
    assert exc.value.line_no == 2


def test_end_without_response_is_rejected():
    with pytest.raises(DialogueError) as exc:
        parse("<ASK> A?\n<END>\n")
    assert exc.value.line_no == 2


def test_text_outside_any_tag_is_rejected():
    with pytest.raises(DialogueError) as exc:
        parse("just some prose\n<ASK> A?\n<RESPONSE> B.\n<END>\n")
    assert exc.value.line_no == 1
    assert "outside any tag" in str(exc.value)


def test_file_with_no_tags_is_rejected():
    with pytest.raises(DialogueError):
        parse("This is an ordinary paragraph of prose.\n")


def test_unknown_tag_is_treated_as_text_and_rejected():
    """`<NOPE>` is not a tag, so it's stray text -- and stray text before any
    real tag is an error rather than being silently swallowed."""
    with pytest.raises(DialogueError) as exc:
        parse("<NOPE> hello\n")
    assert exc.value.line_no == 1


def test_error_message_names_the_source_file():
    with pytest.raises(DialogueError) as exc:
        list(parse_dialogue("<RESPONSE> hi\n", source="bad.dlg"))
    assert "bad.dlg:1" in str(exc.value)


def test_empty_file_yields_nothing():
    assert parse("") == []
    assert parse("\n\n   \n") == []


# --- serialization ----------------------------------------------------------

def test_serialization_uses_role_tokens_and_ends_the_turn():
    conv = Conversation(
        turns=[Turn(ASK, "What is water?", 1), Turn(RESPONSE, "Water is H2O.", 2)]
    )
    out = serialize_for_training(conv)
    assert out.startswith(f"{ROLE_TOKENS[ASK]} What is water?")
    assert f"{ROLE_TOKENS[RESPONSE]} Water is H2O." in out
    # The end-of-turn marker is what lets generation know when to stop.
    assert out.rstrip().endswith(END_TURN_TOKEN)


def test_serialization_round_trips_through_the_parser():
    """Serialized text is a different language (role tokens, not tags), but
    the content must survive intact."""
    original = parse(
        "<CONTEXT> Science.\n<ASK> A?\n<ACTION> go()\n<RESULT> done\n"
        "<RESPONSE> B.\n<END>\n"
    )
    out = serialize_for_training(original[0])
    for turn in original[0].turns:
        assert turn.text in out
    assert original[0].context in out


def test_serialize_all_separates_conversations():
    convs = parse("<ASK> A?\n<RESPONSE> 1.\n<END>\n<ASK> B?\n<RESPONSE> 2.\n<END>\n")
    out = serialize_all(convs)
    assert out.count(END_TURN_TOKEN) == 2


# --- store ------------------------------------------------------------------

@pytest.fixture()
def isolated_interaction_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INTERACTION_DB", tmp_path / "interaction_test.sqlite3")
    return config.INTERACTION_DB


def test_store_records_turns_and_transitions(isolated_interaction_db):
    convs = parse(
        "<ASK> A?\n<ACTION> go()\n<RESULT> done\n<RESPONSE> B.\n<END>\n"
    )
    summary = store.learn_from_conversations(convs, source="t.dlg")
    assert summary["conversations"] == 1
    assert summary["turns"] == 4

    s = store.stats()
    assert s["conversations"] == 1
    assert s["turns"] == 4
    assert s["turns_by_role"][ASK] == 1
    assert s["exchanges_seen"] == 1

    transitions = dict(((f, t), c) for f, t, c in store.top_transitions(50))
    assert transitions[("START", ASK)] == 1
    assert transitions[(ASK, ACTION)] == 1
    assert transitions[(ACTION, RESULT)] == 1
    assert transitions[(RESULT, RESPONSE)] == 1
    assert transitions[(RESPONSE, "END")] == 1


def test_store_counts_accumulate_across_files(isolated_interaction_db):
    convs = parse("<ASK> A?\n<RESPONSE> B.\n<END>\n")
    store.learn_from_conversations(convs, source="one.dlg")
    store.learn_from_conversations(convs, source="two.dlg")

    transitions = dict(((f, t), c) for f, t, c in store.top_transitions(50))
    assert transitions[("START", ASK)] == 2
    assert store.stats()["conversations"] == 2


def test_reingesting_the_same_file_replaces_its_turns(isolated_interaction_db):
    """Editing a dialogue file and re-ingesting must not leave the old turns
    sitting alongside the new ones."""
    store.learn_from_conversations(
        parse("<ASK> A?\n<RESPONSE> old.\n<END>\n"), source="same.dlg")
    store.learn_from_conversations(
        parse("<ASK> A?\n<RESPONSE> new.\n<END>\n"), source="same.dlg")

    assert store.stats()["conversations"] == 1
    responses = [r for _, r in store.sample_exchanges(10)]
    assert responses == ["new."]


def test_action_vocabulary_records_name_and_arity(isolated_interaction_db):
    convs = parse(
        "<ASK> Do it.\n"
        "<ACTION> set_heat(temperature=100)\n<RESULT> ok\n"
        "<RESPONSE> Done.\n<END>\n"
        "<ASK> Again.\n"
        "<ACTION> set_heat(temperature=200)\n<RESULT> ok\n"
        "<RESPONSE> Done.\n<END>\n"
    )
    store.learn_from_conversations(convs, source="a.dlg")
    actions = store.top_actions()
    assert actions[0][0] == "set_heat"
    assert actions[0][1] == 1        # arity
    assert actions[0][2] == 2        # used twice


@pytest.mark.parametrize("text,expected", [
    ("count_documents()", ("count_documents", 0)),
    ("set_heat(temperature=100)", ("set_heat", 1)),
    ('search(topic="bees", limit=4)', ("search", 2)),
    ('note(text="a, b, c")', ("note", 1)),          # quoted comma is not an argument
    ("outer(inner(a, b))", ("outer", 1)),           # nested call is one argument
    ("not call shaped", ("not call shaped", 0)),
])
def test_action_parsing(text, expected):
    from pattern_learner.interaction.store import _action_name_and_arity
    assert _action_name_and_arity(text) == expected


# --- answering --------------------------------------------------------------

def test_build_prompt_ends_on_the_response_token():
    """The prompt must stop exactly where training data had the reply begin;
    that framing is the entire mechanism behind answering."""
    from pattern_learner.interaction.respond import build_prompt

    prompt = build_prompt("How do I boil water?")
    assert prompt.rstrip().endswith(ROLE_TOKENS[RESPONSE])
    assert ROLE_TOKENS[ASK] in prompt


def test_build_prompt_includes_context_when_given():
    from pattern_learner.interaction.respond import build_prompt

    prompt = build_prompt("A?", context="Science.")
    assert prompt.startswith(ROLE_TOKENS["CONTEXT"])


def test_respond_refuses_a_tokenizer_without_role_tokens():
    """Rather than silently returning a plain continuation dressed up as an
    answer, which would look like it worked."""
    from pattern_learner.interaction.respond import DialogueUnsupported, respond

    class _OldTokenizer:
        role_ids: dict = {}
        end_turn_id = None
        supports_dialogue = False

    with pytest.raises(DialogueUnsupported):
        respond(object(), _OldTokenizer(), "A?")


def test_stop_ids_include_every_role_token():
    from pattern_learner.interaction.respond import stop_ids_for

    class _Tok:
        role_ids = {ASK: 5, RESPONSE: 6}
        end_turn_id = 7

    assert sorted(stop_ids_for(_Tok())) == [5, 6, 7]


# --- tokenizer integration --------------------------------------------------

def test_role_tokens_are_registered_as_special(tmp_path):
    """If BPE splits a role token into fragments, the model can never see a
    turn boundary as one symbol and the format is pointless."""
    from pattern_learner.tokenizer.train_tokenizer import SPECIAL_TOKENS, train_tokenizer
    from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer

    for token in list(ROLE_TOKENS.values()) + [END_TURN_TOKEN]:
        assert token in SPECIAL_TOKENS

    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        (f"{ROLE_TOKENS[ASK]} What is water?\n"
         f"{ROLE_TOKENS[RESPONSE]} Water is H2O.\n{END_TURN_TOKEN}\n") * 50,
        encoding="utf-8",
    )
    tok_path = tmp_path / "tokenizer.json"
    train_tokenizer(corpus_path=corpus, vocab_size=300, out_path=tok_path)

    tok = PatternTokenizer(path=tok_path)
    assert tok.supports_dialogue
    assert tok.end_turn_id is not None
    assert set(tok.role_ids) >= {ASK, RESPONSE}

    # Each structural token must encode to exactly one id.
    for token in (ROLE_TOKENS[ASK], ROLE_TOKENS[RESPONSE], END_TURN_TOKEN):
        assert len(tok.encode(token, add_special_tokens=False)) == 1
