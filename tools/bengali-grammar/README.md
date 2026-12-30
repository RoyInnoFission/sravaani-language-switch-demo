# শব্দের গঠন

Open index.html in a browser. No server, microphone, telemetry or patient data is involved.
Enter one word, or two parts separated by +, a space or a hyphen. Use the meaning guide to
distinguish six compound relations. Examples include বিদ্যালয়, নীলকণ্ঠ and সৎ + জন.

Run `node test.cjs` for regression checks and `python3 build.py /tmp/grammar.html` for a
single-file copy. With Python 3.11+ you may append the path to the reviewed bn_in.zip from
[OpenSLR 37](https://www.openslr.org/37/). Google collected these recordings.
The optional build extracts only distinct normalized Bengali forms from the Indian transcript
index. This modified list is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Keep the archive and generated edition outside the repository. The optional list is independent
of Vaani's ASR vocabulary.

## Interpretation and limits

The authored examples distinguish meaning (সমাস) from sound changes (সন্ধি).
The rules model common Sanskrit-derived joins in Bengali spelling and selected exceptions.
For other words a prefix index narrows possible left parts. A proposed second part must occur
in the lookup set and rejoining must reproduce the input. A candidate can be coincidental.
The engine cannot infer the intended meaning from spelling alone. It does not parse sentences,
recursively analyse long compounds, cover every historical or colloquial change, or correct names.
Tests check expected behaviour and consistency, not independent linguistic accuracy.

Reading references for the categories and boundary rules include
[NSOU CC-BG-04, p. 95](https://www.wbnsou.ac.in/online_services/SLM_UGC_DEB/UG/SOH/HBG/1st%20Year/CC-BG-04.pdf#page=95),
[Bengali decompounding research](https://doras.dcu.ie/20374/1/bncompound.pdf)
and [সন্ধি examples](https://www.ebanglalibrary.com/lessons/২-৩-সন্ধি/).

## Name checks in SraVaani

Run `node tools/bengali-grammar/export-names.cjs` to print the reviewed
joins in UTF-8. The runtime table lives in `playback/data/bn-name-joins.tsv`.
The offline explorer and name rules come from Vaani ASR_enhancements b2b83b0.
