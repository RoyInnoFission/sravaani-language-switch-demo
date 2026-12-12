import itertools
from http.server import ThreadingHTTPServer
import json
import threading
import unittest
from unittest.mock import Mock
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np

from acoustic_classifier import boundaries, decode_path, score_features, transition_cost
from detector import LANGUAGES, HOP, Change, Observation, Span, route
from sravaani import token_in_language, SraVaaniLanguageID
from voicebot_worker import transcribe, Handler
from playback.live_decoder import Stream


class EnglishTests(unittest.TestCase):
    def test_scripts(self):
        for lang, word in (("en", "▁appointment"), ("hi", "▁नमस्ते"), ("bn", "▁বাংলা")):
            for candidate in LANGUAGES:
                self.assertEqual(token_in_language(word, candidate), lang == candidate)
        self.assertTrue(token_in_language("▁café", "en"))
        self.assertFalse(token_in_language("▁helloবাংলা", "en"))
        self.assertTrue(token_in_language("123!?", "en"))

    def test_all_six_routing_directions_preserve_pcm(self):
        for source, target in itertools.permutations(LANGUAGES, 2):
            labels = [source]*3 + [target]*4
            packets = [i.to_bytes(2,"little")*HOP for i in range(len(labels))]
            observer = Mock(side_effect=[Observation(True, lang, .95, .8) for lang in labels])
            events = list(route(packets, observer, source))
            self.assertEqual([(x.previous,x.language) for x in events if isinstance(x, Change)], [(source,target)])
            self.assertEqual(b"".join(x.pcm for x in events if isinstance(x, Span)), b"".join(packets))

    def test_viterbi_matches_exhaustive_search(self):
        scores = np.array([[3,0,0],[0,0,5],[0,4,1],[1,4,0]], float)
        active = [True,True,False,True]
        penalty = 2
        def objective(path):
            prev = 0
            total = 0
            for i,state in enumerate(path):
                if not active[i] and state != prev:
                    return -np.inf
                total += (scores[i,state] if active[i] else 0) - penalty*(state!=prev)
                prev = state
            return total
        expected = max(itertools.product(range(3), repeat=4), key=objective)
        actual = decode_path(scores, active, "hi", penalty, LANGUAGES)
        self.assertEqual(objective(actual), objective(expected))
        self.assertEqual(actual[1], actual[2])

    def test_english_gate_preserves_indic_log_odds(self):
        probe = dict(coef=np.zeros((2,3)),bias=np.array([0,0,-100]),
                     legacy_coef=np.array([1.,-1.]),legacy_bias=np.array(0.),
                     penalty=np.array(4.),english_penalty=np.array(20.))
        vectors = np.array([[0,2],[4,0],[1,0],[0,3]],float)
        scores = score_features(vectors,probe)
        odds = vectors @ probe["legacy_coef"]
        np.testing.assert_allclose(scores[:,1]-scores[:,0],odds)
        binary = decode_path(odds,[True]*4,"hi",4)
        combined = decode_path(scores,[True]*4,"hi",transition_cost(probe),LANGUAGES)
        np.testing.assert_array_equal(binary,combined)

    def test_english_votes_do_not_count_as_other(self):
        model = Mock(blank=4, scripts=["en", "en", "en", "other"])
        model.emissions.return_value = np.eye(5)[[0,4,1,4,2]]
        lid = object.__new__(SraVaaniLanguageID)
        lid.model = model
        lid.speech_regions = lambda pcm: [{"start":0,"end":16000}]
        self.assertEqual(lid(bytes(32000),16000).language,"en")

    def test_worker_rejects_bad_pcm_and_language(self):
        model = Mock(languages=LANGUAGES)
        for pcm, lang in ((bytes(3201),"en"),(bytes(3200),"fr"),(bytes(960002),"en")):
            with self.assertRaises(ValueError):
                transcribe(model,pcm,lang)
        with self.assertRaises(ValueError):
            Stream(model, "fr")

    def test_worker_silence_and_phone_contract(self):
        model = Mock(languages=LANGUAGES, penalty=3, probe={"coef":np.zeros((2048,3))})
        model.speech_regions.return_value = []
        for field in (None, "phone"):
            result = transcribe(model, bytes(16000), "en", field)
            self.assertEqual(result["text"], "")
            self.assertEqual(result["language"], "en")
            self.assertEqual(result["audio_ms"],500)
        model.analyze.assert_not_called()

    def test_http_contract_matches_gateway(self):
        with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
            server.authority = f"127.0.0.1:{server.server_port}"
            server.model = Mock(languages=LANGUAGES, penalty=3, probe={"coef":np.zeros((2048,3))})
            server.lock = threading.Lock()
            thread = threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            base = "http://"+server.authority
            try:
                with urlopen(base+"/health") as response:
                    self.assertEqual(json.load(response)["languages"],list(LANGUAGES))
                request = Request(base+"/transcribe?language=en",data=bytes(3200),
                                  headers={"Content-Type":"application/octet-stream"})
                with urlopen(request) as response:
                    self.assertEqual(json.load(response)["language"],"en")
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(base+"/transcribe?language=fr",data=bytes(3200)))
                self.assertEqual(error.exception.code,400)
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(base+"/transcribe?language=en",data=bytes(3200),headers={"Origin":"https://example.com"}))
                self.assertEqual(error.exception.code,403)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
