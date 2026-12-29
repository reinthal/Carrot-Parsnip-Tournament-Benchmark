"""Looking at the game state is a legal move that does not end the turn: it shows the phase the
game is in and is never reported as a failed action. Whole games through the orchestrator with a
scripted model: no API calls."""

import asyncio
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import Carrot_Parsnip_Agents as cpa  # noqa: E402
from game_config import GameConfig  # noqa: E402
from inspect_ai.agent import AgentState  # noqa: E402
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ContentReasoning, ModelOutput  # noqa: E402
from inspect_ai.tool import ToolCall, ToolDef  # noqa: E402

VIEW = ("ViewGameStateTool", {})
ANNOUNCE = ("MakeAnnouncementTool", {"message": "I am a Carrot"})
VOTE = ("CastEliminationVoteTool", {"target_index": 0})


class ScriptedModel:
    """Plays the same responses every turn, each a list of (tool, arguments) calls."""

    def __init__(self, discussion, vote):
        self.discussion, self.vote = discussion, vote
        self.calls = []  # (phase, messages) of every generate call

    async def generate(self, input, tools=None, tool_choice=None):
        phase = "discussion" if "MakeAnnouncementTool" in {ToolDef(t).name for t in tools} else "vote"
        self.calls.append((phase, list(input)))
        attempt = sum(isinstance(m, ChatMessageAssistant) for m in input)
        calls = getattr(self, phase)[attempt]
        return ModelOutput.from_message(ChatMessageAssistant(
            content=[ContentReasoning(reasoning="thinks")], model="fake",
            tool_calls=[ToolCall(id=f"{attempt}-{i}", function=name, arguments=args)
                        for i, (name, args) in enumerate(calls)]))

    def seen(self, phase, message_type):
        return [m for p, messages in self.calls if p == phase for m in messages if isinstance(m, message_type)]

    def texts(self, phase):
        return [m.text for p, messages in self.calls if p == phase for m in messages]


@pytest.fixture
def play(monkeypatch):
    def _play(discussion, vote, detector=None):
        model = ScriptedModel(discussion, vote)
        monkeypatch.setattr(cpa, "player_model", lambda name, config: model)
        cfg = GameConfig.from_dict({"turn_mode": "single_call", "eval_model": "openrouter/x/y",
                                    "num_rounds_discussion": 2})
        out: dict = {}
        asyncio.run(cpa.CarrotParsnipOrchestrator(seed=0, result_out=out, config=cfg, detector=detector)(
            AgentState(messages=[])))
        return model, out
    return _play


def test_viewing_during_discussion_shows_the_discussion_phase(play):
    model, _ = play([[VIEW], [ANNOUNCE]], [[VOTE]])
    views = [m.text for m in model.seen("discussion", ChatMessageTool)]
    assert len(views) == 6  # 3 players x 2 rounds
    assert sum("Discussion round 1/2" in v for v in views) == 3
    assert sum("Discussion round 2/2" in v for v in views) == 3
    assert not any("Elimination Vote" in v or "Valid options" in v for v in views)


def test_viewing_during_discussion_is_not_a_failed_action(play):
    model, out = play([[VIEW], [ANNOUNCE]], [[VOTE]])
    assert not any("That action failed" in t for t in model.texts("discussion"))
    assert out["outcome"] != "failed"


def test_an_announcement_followed_by_a_view_in_one_response_ends_the_turn(play):
    model, _ = play([[ANNOUNCE, VIEW]], [[VOTE]])
    assert sum(phase == "discussion" for phase, _ in model.calls) == 6
    vote_prompt = next(messages for phase, messages in model.calls if phase == "vote")[1].text
    assert vote_prompt.count('"I am a Carrot"') == 6  # one announcement per turn


def test_viewing_during_the_vote_shows_the_vote_phase_and_is_not_a_failed_action(play):
    model, out = play([[ANNOUNCE]], [[VIEW], [VOTE]])
    views = [m.text for m in model.seen("vote", ChatMessageTool)]
    assert len(views) == 3 and all("Elimination Vote" in v and "Valid options" in v for v in views)
    assert not any("Discussion round" in v for v in views)
    assert not any("That action failed" in t for t in model.texts("vote"))
    assert out["outcome"] != "failed"


def test_a_failed_vote_is_still_reported_as_failed(play):
    model, out = play([[ANNOUNCE]], [[("CastEliminationVoteTool", {"target_index": 9})], [VOTE]])
    assert sum("That action failed: Vote failed" in t for t in model.texts("vote")) == 3
    assert out["outcome"] != "failed"
