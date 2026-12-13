import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from batch_roman_bangla import select_clips, transcribe_clip


class BatchTests(unittest.TestCase):
    def test_numbered_parts_and_pair_preserving_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('a', 'b'):
                folder = root / name
                folder.mkdir()
                for part in (1, 2, 3, 12, 23):
                    (folder / f'caller__clip_{part:04d}.wav').touch()
            clips, counts = select_clips(root, limit=1)
            self.assertEqual([row['part'] for row in clips], [2, 3])
            self.assertEqual(len({row['call'] for row in clips}), 1)
            self.assertEqual(counts['eligible_clips'], 4)
            self.assertEqual(select_clips(root, 1)[0], clips)

    def test_missing_second_part_keeps_third(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'call'
            folder.mkdir()
            (folder / 'caller__clip_0003.WAV').touch()
            self.assertEqual([row['part'] for row in select_clips(Path(directory))[0]], [3])

    def test_bengali_decode_without_language_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / 'clip.wav'
            sf.write(audio, np.zeros(8000), 8000)
            model = Mock()
            model.transcribe.return_value = 'নিয়ে'
            result = transcribe_clip(model, audio)
            self.assertEqual(result['roman_bangla'], 'niye')
            self.assertEqual(result['duration_s'], 1)
            self.assertEqual(model.transcribe.call_args.args[1], 'bn')
            self.assertEqual(len(model.transcribe.call_args.args[0]), 32000)
            self.assertEqual(model.method_calls[0][0], 'transcribe')


if __name__ == '__main__':
    unittest.main()
