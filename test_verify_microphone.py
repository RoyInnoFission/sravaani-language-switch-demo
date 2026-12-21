import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from verify_microphone import ROOT, verify
from playback.separate import DIGESTS
from playback.speaker_tracks import DIGESTS as TRACKS


class MicrophoneReleaseTests(unittest.TestCase):
    def test_missing_or_changed_files_fail_verification(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "assets").mkdir()
            path = root / "assets/microphone-models.json"
            path.write_text(json.dumps({"model": hashlib.sha256(b"good").hexdigest()}))
            self.assertTrue(verify(root))
            (root / "model").write_bytes(b"bad")
            self.assertTrue(verify(root))
            (root / "model").write_bytes(b"good")
            self.assertEqual(verify(root), [])
            path.write_text("{}")
            self.assertTrue(verify(root))

    def test_runtime_and_manifest_agree(self):
        manifest = json.loads((ROOT / "assets/microphone-models.json").read_text())
        self.assertEqual(manifest[".local-demo/libri3mix.onnx"], DIGESTS["libri3mix"])
        for name, digest in TRACKS.items():
            self.assertEqual(manifest[f".local-demo/sortformer-test/{name}.onnx"], digest)
