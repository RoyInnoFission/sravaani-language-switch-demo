"""Playback control. Transcript acceptance still belongs to the speaker guard."""

import unicodedata

# These are fast paths, not a list of everything a caller may say.
FAST = frozenset(
    unicodedata.normalize(
        "NFC",
        """
stop wait pause hold repeat listen no cancel sorry tomorrow today
থামুন দাঁড়ান শুনুন না কাল আজ থামো
रुको रुकिए रुकिये सुनिए नहीं कल आज ठहरिए
""",
    ).split()
)
ACK = frozenset(
    unicodedata.normalize(
        "NFC",
        """
um uh hmm hm mm ah oh huh hello hi yes okay ok yeah yep right ha
হুম হুঁ হ্যাঁ আচ্ছা হ্যালো ঠিক আছে জি
हाँ हां अच्छा हम्म हूँ जी ठीक है हेलो
""",
    ).split()
)


def words(text):
    text = unicodedata.normalize("NFC", text.casefold())
    return "".join(
        " " if unicodedata.category(c).startswith("P") else c for c in text
    ).split()


def caller_speech(text, active_samples):
    """Allow a normal reply without a command. Avoid clicks and listening noises."""
    tokens = [w for w in words(text) if w not in ACK and any(c.isalnum() for c in w)]
    if not tokens:
        return False
    if any(w in FAST for w in tokens) or tokens in (
        ["hold", "on"],
        ["একটু", "অপেক্ষা"],
        ["एक", "मिनट"],
    ):
        return active_samples >= 160 * 16
    if len(set(tokens)) >= 2:
        return active_samples >= 480 * 16
    # A name or a one-word answer can also take the floor.
    return len(tokens) == 1 and active_samples >= 640 * 16 and len(tokens[0]) >= 3


def signal_fields(turn):
    if not turn or "interruption" not in turn:
        return {}
    return {"interruption": int(turn["interruption"] == 1)}
