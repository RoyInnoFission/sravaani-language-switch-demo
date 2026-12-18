"""Bounded CTC prefix search on the shared encoder's mixed-language scores."""
from difflib import SequenceMatcher
from functools import lru_cache
from math import exp

import numpy as np
from wordfreq import zipf_frequency


def compact_frames(scores, allowed, blank, *, alternatives=4):
    """Keep the top nonblank alternatives plus blank without retaining dense logits."""
    symbols = allowed[allowed != blank]
    values = scores[:, symbols]
    k = min(alternatives, len(symbols))
    indices = np.argpartition(values, -k, axis=1)[:, -k:]
    logits = np.column_stack((scores[:, blank], np.take_along_axis(values, indices, axis=1)))
    return symbols[indices], np.exp(logits - logits.max(axis=1, keepdims=True))


@lru_cache(maxsize=16384)
def english_word_weight(word):
    if len(word) < 3 or not word.isascii() or not word.isalpha():
        return 1.
    return exp(-0.6 * max(0., 3.5 - zipf_frequency(word.lower(), "en")))


def prefix_decode(ids, weights, width=4, render=None, *, pieces=None, word_weight=english_word_weight,
                  score_last=True, context_weight=None):
    def penalty(state):
        return context_weight(*state) if context_weight else word_weight(state[1])

    beam = {(): (1., 0.)}
    tails = {(): ("", "")}
    for frame, probs in zip(ids.tolist(), weights.tolist()):
        following = {}
        next_tails = {}
        for prefix, (blank, nonblank) in beam.items():
            total = blank + nonblank
            same = following.setdefault(prefix, [0., 0.])
            same[0] += total * probs[0]
            if pieces is not None:
                next_tails[prefix] = tails[prefix]
            for symbol, prob in zip(frame, probs[1:]):
                # A repeated symbol creates a new token only after a blank.
                if prefix and prefix[-1] == symbol:
                    same[1] += nonblank * prob
                    mass = blank
                else:
                    mass = total
                if mass:
                    extension = prefix + (symbol,)
                    if pieces is not None:
                        piece = pieces[symbol]
                        previous, current = tails[prefix]
                        if piece.startswith("▁"):
                            mass *= penalty(tails[prefix])
                            next_tails[extension] = current, piece[1:]
                        else:
                            next_tails[extension] = previous, current + piece
                    following.setdefault(extension, [0., 0.])[1] += mass * prob
        ranked = sorted(following, key=lambda p: sum(following[p]), reverse=True)[:width]
        scale = sum(following[ranked[0]])
        beam = {p: (following[p][0]/scale, following[p][1]/scale) for p in ranked}
        tails = next_tails
    if render is None:
        return list(max(beam, key=lambda p: sum(beam[p])))
    # Different token sequences/scripts may support the same wording.
    support = {}
    for prefix, mass in beam.items():
        text = render(list(prefix))
        factor = penalty(tails[prefix]) if pieces is not None and score_last else 1.
        support[text] = support.get(text, 0.) + sum(mass) * factor
    return max(support, key=support.get)


def mixed_transcript(ids, weights, tokenizer, render, edits=None):
    baseline = prefix_decode(ids, weights, render=render)
    words = baseline.split()
    def english(word):
        return word.isascii() and word.isalpha()
    eligible = {i for i, word in enumerate(words) if english_word_weight(word) < 1.
                and any(english(words[j]) for j in (i-1, i+1) if 0 <= j < len(words))}
    if not eligible:
        return baseline
    pieces = {int(i): tokenizer.id_to_piece(int(i)) for i in np.unique(ids)}
    alternative = prefix_decode(ids, weights, width=8, render=render, pieces=pieces).split()
    # Keep the baseline's word boundaries and scripts. Accept only a
    # one-letter acoustic competitor supported by the second search.
    for op, a, b, c, d in SequenceMatcher(None, words, alternative, autojunk=False).get_opcodes():
        if op == "replace" and b-a == d-c:
            for i, candidate in zip(range(a, b), alternative[c:d]):
                if (i in eligible and english(candidate) and len(candidate) == len(words[i])
                        and sum(x != y for x, y in zip(candidate, words[i])) == 1
                        and english_word_weight(candidate) == 1.):
                    if edits is not None:
                        edits.append((words[i], candidate))
                    words[i] = candidate
    return " ".join(words)
