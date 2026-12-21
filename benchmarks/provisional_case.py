"""Controlled reconstruction of the reported state, not the missing recording."""
from unittest.mock import Mock
import os
from playback.speech_check import SpeakerGuard, CallerIdentity
from test_caller_fusion import sample


def main():
    os.environ.update(SRAVAANI_ADAPTIVE_CALLER="on", SRAVAANI_SEGMENT_GATE="on",
                      SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="wideband")
    guard = SpeakerGuard(Mock(), CallerIdentity(isolate_caller=False))
    gate = guard.gate
    gate.opening = False
    for turn in range(1, 5):
        guard.turn = turn
        probe = sample(1., 1., telephone=False) if turn == 1 else sample(.365, .351, telephone=False)
        # A possible explanation, not measured quality in the original call.
        voice = 1. if turn == 1 else .55
        result = gate.decision([(probe, 0., voice, 24000, 0., False)], True)
        assert result["accepted"] and not result["voice_match"] and not result["reference_ready"]
        print(turn, result["status"], result["learned_examples"], result["model_scores"])
    assert gate.evaluate(probe, 24000, False, .55) == (False, "uncertain")
    assert gate.evaluate(probe, 2000, True, .55) == (False, "short")


if __name__ == "__main__":
    main()
