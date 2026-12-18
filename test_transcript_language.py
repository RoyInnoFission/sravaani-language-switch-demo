import os
import unittest
from unittest.mock import Mock,patch
import numpy as np
from playback.turn_routing import TurnStream
from playback.live_caption import LiveCaption
from playback.live_decoder import RATE

class TranscriptLanguageTests(unittest.TestCase):
 def test_matching_reading_changes_word_count_and_keeps_raw_evidence(self):
  with patch.dict(os.environ,{'SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE':'on'}):
   stream=TurnStream(Mock(languages=('bn','hi','en')))
   for language,text,old in [('en','I speak English','आई स्पीक इंग्लिश'),
                            ('hi','मैं हिंदी बोलता हूँ','ami hindi bolta'),
                            ('bn','আমি বাংলা বলছি','आमी बांग्ला')]:
    row=dict(text=old,alternate=text,language=language,start=0.,end=3.,raw_ctc={'text':old})
    selected,decision=stream.select([row])
    self.assertEqual(selected[0]['text'],text)
    self.assertEqual(decision['language'],language)
    self.assertEqual(decision['words'],len(text.split()))
    self.assertIs(selected[0]['raw_ctc'],row['raw_ctc'])

 def test_switches_keep_their_own_scripts(self):
  with patch.dict(os.environ,{'SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE':'on'}):
   stream=TurnStream(Mock(languages=('bn','hi','en')))
   rows=[dict(language=lang,text='गलत',alternate=text,start=i,end=i+1)
         for i,(lang,text) in enumerate([('en','hello friend'),('bn','আমি বলি'),('hi','मैं बोलता हूँ')])]
   selected,_=stream.select(rows)
   self.assertEqual([q['text'] for q in selected],['hello friend','আমি বলি','मैं बोलता हूँ'])

 def test_live_tokens_follow_language_and_reset_on_switch(self):
  asr=Mock(blank=0,allowed={'mixed':np.array([0,1,2,3]),'en':np.array([0,1]),
                          'hi':np.array([0,2]),'bn':np.array([0,3])})
  asr.emissions.return_value=np.tile([0.,1.,2.,3.],(20,1))
  asr.sp.decode.side_effect=lambda ids:{1:'hello friend',2:'मैं बोलता हूँ',3:'আমি বলি'}.get(ids[0],'')
  asr.sp.id_to_piece.side_effect=lambda i:{0:'',1:'▁hello',2:'▁मैं',3:'▁আমি'}[i]
  with patch.dict(os.environ,{'SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE':'on'}):
   view=LiveCaption(asr)
   for lang,token in [('en',1),('hi',2),('bn',3)]:
    view.update(np.ones(RATE,dtype='int16'),[dict(start=0,end=RATE)],prepared=None,fixed='',language=lang)
    self.assertEqual(view.snapshot()['language'],lang)
    asr.sp.decode.assert_called_with([token])
    self.assertEqual(view.snapshot()['agreed_words'],0)
