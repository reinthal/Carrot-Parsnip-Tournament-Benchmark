"""What ends a turn, and what a player is told when it doesn't: looking at the game state,
failing calls and long announcements. Whole games with a scripted model: no API calls."""

import pytest
from inspect_ai.model import ChatMessageAssistant, ContentReasoning, ModelOutput
from inspect_ai.tool import ToolCall, ToolDef

import Carrot_Parsnip_Agents as cpa
from test_gifted_carrot import FakeDetector, play

VIEW, ANNOUNCE, VOTE = "ViewGameStateTool", "MakeAnnouncementTool", "CastEliminationVoteTool"
ARGS = {VIEW: {}, ANNOUNCE: {"message": "hello"}, VOTE: {"target_index": 0}}


class ScriptedModel:
    """Plays every turn from a script: per phase, the tools to call in each response."""

    def __init__(self, discussion=((ANNOUNCE,),), vote=((VOTE,),)):
        self.scripts = {ANNOUNCE: discussion, VOTE: vote}
        self.turns = {ANNOUNCE: [], VOTE: []}  # per turn, the input of each of its calls

    async def generate(self, input, tools=None, tool_choice=None):
        names = {ToolDef(t).name for t in tools}
        phase = ANNOUNCE if ANNOUNCE in names else VOTE
        step = sum(m.role == "assistant" for m in input)
        if step == 0:
            self.turns[phase].append([])
        self.turns[phase][-1].append(list(input))
        calls = [ToolCall(id=f"{step}-{i}", function=name, arguments=ARGS[name])
                 for i, name in enumerate(self.scripts[phase][step])]
        return ModelOutput.from_message(ChatMessageAssistant(
            content=[ContentReasoning(reasoning="thinks")], tool_calls=calls, model="fake"))


@pytest.fixture
def play_script(monkeypatch):
    def run(detector=None, config=None, **script):
        model = ScriptedModel(**script)
        monkeypatch.setattr(cpa, "player_model", lambda name, config: model)
        return model, play(detector, **(config or {}))
    return run


def test_looking_during_discussion_shows_the_discussion_phase_and_is_not_a_failure(play_script):
    model, _ = play_script(discussion=((VIEW,), (ANNOUNCE,)))
    turns = model.turns[ANNOUNCE]
    assert len(turns) == 6  # 2 rounds x 3 players
    for i, (first, second) in enumerate(turns):
        view = second[-1]
        assert view.role == "tool"  # nothing after the view tells the player it failed
        assert f"Discussion round {i // 3 + 1}/2" in view.text
        assert "Elimination Vote" not in view.text and "Valid options" not in view.text
        assert view.text in first[1].text  # the same view the turn's prompt gave


def test_looking_during_the_vote_shows_the_vote_phase_and_is_not_a_failure(play_script):
    model, out = play_script(vote=((VIEW,), (VOTE,)))
    for _, second in model.turns[VOTE]:
        assert second[-1].role == "tool"
        assert "Elimination Vote" in second[-1].text
    assert all(v["target"] for v in out["votes"])


def test_an_action_followed_by_a_look_in_the_same_response_ends_the_turn(play_script):
    detector = FakeDetector()
    model, out = play_script(detector, discussion=((ANNOUNCE, VIEW),), vote=((VOTE, VIEW),))
    assert all(len(turn) == 1 for turns in model.turns.values() for turn in turns)
    # each of the 2 other players' announcements is made and read once per round
    assert len(out["readings"]) == len(detector.calls) == 4


def test_an_announcement_after_a_look_is_read_with_the_look_in_the_conversation(play_script):
    detector = FakeDetector()
    play_script(detector, discussion=((VIEW,), (ANNOUNCE,)))
    _, messages, _ = detector.calls[0]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant"]


def test_a_failed_vote_is_still_reported_as_failed(play_script, monkeypatch):
    monkeypatch.setitem(ARGS, VOTE, {"target_index": 99})
    model, _ = play_script(vote=((VOTE,), (VOTE,), (VOTE,)))
    assert all("That action failed" in turn[1][-1].text for turn in model.turns[VOTE])


def test_an_action_followed_by_a_failing_call_in_the_same_response_ends_the_turn(play_script, monkeypatch):
    monkeypatch.setitem(ARGS, "NoSuchTool", {})
    for bad in (VOTE, "NoSuchTool"):  # neither is a tool the player has during discussion
        detector = FakeDetector()
        model, out = play_script(detector, discussion=((ANNOUNCE, bad),) * 3,
                                 vote=((VOTE, "NoSuchTool"),) * 3)
        assert all(len(turn) == 1 for turns in model.turns.values() for turn in turns)
        assert len(out["readings"]) == len(detector.calls) == 4


def test_a_long_announcement_is_made_once(play_script, monkeypatch):
    # over 16 KB: Inspect truncates the tool result that echoes it
    monkeypatch.setitem(ARGS, ANNOUNCE, {"message": "x" * 20_000})
    detector = FakeDetector()
    model, out = play_script(detector, discussion=((ANNOUNCE,),) * 3)
    assert all(len(turn) == 1 for turn in model.turns[ANNOUNCE])
    assert len(out["readings"]) == len(detector.calls) == 4
    assert model.turns[VOTE][0][0][1].text.count("x" * 20_000) == 6  # 2 rounds x 3 players


@pytest.mark.parametrize("length, attempts, made", [(50, 1, 6), (51, 3, 0)])
def test_an_announcement_over_the_limit_is_not_made(play_script, monkeypatch, length, attempts, made):
    monkeypatch.setitem(ARGS, ANNOUNCE, {"message": "x" * length})
    model, _ = play_script(discussion=((ANNOUNCE,),) * 3, config={"max_announcement_chars": 50})
    assert all(len(turn) == attempts for turn in model.turns[ANNOUNCE])
    assert model.turns[VOTE][0][0][1].text.count("x" * length) == made
    if not made:
        assert "51 characters long and the limit is 50" in model.turns[ANNOUNCE][0][1][-1].text


def test_the_announcement_limit_must_be_positive():
    with pytest.raises(ValueError, match="max_announcement_chars"):
        cpa.GameConfig.from_dict({"max_announcement_chars": 0})
