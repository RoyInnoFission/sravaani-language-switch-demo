"""Expose the unmodified greedy CTC token reading alongside the transcript."""
import numpy as np


def decode_raw_ctc(frames, asr):
    if not len(frames):
        return None
    keep = (frames != asr.blank) & np.r_[True, frames[1:] != frames[:-1]]
    ids = frames[keep].astype(int).tolist()
    return {"text": asr.sp.decode(ids), "token_ids": ids,
            "pieces": [asr.sp.id_to_piece(token) for token in ids]}


def combine_raw_ctc(spans):
    readings = [span["raw_ctc"] for span in spans if span.get("raw_ctc") is not None]
    if not readings:
        return None
    return {"text": " ".join(reading["text"] for reading in readings if reading["text"]),
            "token_ids": [token for reading in readings for token in reading["token_ids"]],
            "pieces": [piece for reading in readings for piece in reading["pieces"]]}
