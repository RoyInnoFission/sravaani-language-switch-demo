import unittest
from unittest.mock import patch, Mock
from pathlib import Path
import numpy as np
from playback.age_range import AgeNetwork, age_speech, apparent_age_range, estimate_age_range

class AgeRangeTests(unittest.TestCase):
 def test_invalid_short_and_clipped_inputs_never_get_an_age(self):
  for audio in (np.zeros(16000),np.ones(40000),np.full(40000,np.nan),np.zeros((16000,2))):
   self.assertIsNone(age_speech(audio))
  self.assertIsNone(age_speech(np.zeros(48000)))

 def test_speech_is_selected_before_the_six_second_cap(self):
  x=np.r_[np.zeros(32000),np.full(112000,.01)].astype('float32')
  with patch('faster_whisper.vad.get_speech_timestamps',return_value=[dict(start=32000,end=144000)]):
   y=age_speech(x)
  self.assertEqual(len(y),96000)
  np.testing.assert_allclose(y,.01)

 def test_short_vad_output_stays_unknown(self):
  with patch('faster_whisper.vad.get_speech_timestamps',return_value=[dict(start=8000,end=16000)]):
   self.assertIsNone(age_speech(np.zeros(48000)))

 def test_band_states_its_source_and_does_not_encode_reported_age(self):
  self.assertIsNone(apparent_age_range(float('nan')))
  self.assertIsNone(apparent_age_range(-1))
  a=apparent_age_range(24)
  self.assertEqual((a['min_years'],a['max_years']),(5,40))
  self.assertEqual(a['confidence'],'uncalibrated')
  self.assertEqual(a['model'],'vanpy_ecapa_ann_timit')

 def test_missing_or_weak_audio_does_not_run_embedding(self):
  with patch('playback.age_range.age_model') as model:
   self.assertIsNone(estimate_age_range(np.zeros(8000)))
   model.assert_not_called()
