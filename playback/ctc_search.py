"""Bounded CTC prefix search on the shared encoder's mixed-language scores."""
import numpy as np


def compact_frames(scores, allowed, blank):
    """Keep four nonblank alternatives plus blank without retaining dense logits."""
    symbols = allowed[allowed != blank]
    values = scores[:, symbols]
    k = min(4, len(symbols))
    indices = np.argpartition(values, -k, axis=1)[:, -k:]
    logits = np.column_stack((scores[:, blank], np.take_along_axis(values, indices, axis=1)))
    return symbols[indices], np.exp(logits - logits.max(axis=1, keepdims=True))


def prefix_decode(ids, weights, width=4, render=None):
    beam = {(): (1., 0.)}
    for frame, probs in zip(ids.tolist(), weights.tolist()):
        following = {}
        for prefix, (blank, nonblank) in beam.items():
            total = blank + nonblank
            same = following.setdefault(prefix, [0., 0.])
            same[0] += total * probs[0]
            for symbol, prob in zip(frame, probs[1:]):
                # A repeated symbol creates a new token only after a blank.
                if prefix and prefix[-1] == symbol:
                    same[1] += nonblank * prob
                    mass = blank
                else:
                    mass = total
                if mass:
                    following.setdefault(prefix + (symbol,), [0., 0.])[1] += mass * prob
        ranked = sorted(following, key=lambda p: sum(following[p]), reverse=True)[:width]
        scale = sum(following[ranked[0]])
        beam = {p: (following[p][0]/scale, following[p][1]/scale) for p in ranked}
    if render is None:
        return list(max(beam, key=lambda p: sum(beam[p])))
    # Different token sequences/scripts may support the same wording.
    support = {}
    for prefix, mass in beam.items():
        text = render(list(prefix))
        support[text] = support.get(text, 0.) + sum(mass)
    return max(support, key=support.get)
