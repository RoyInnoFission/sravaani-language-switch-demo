# What does the local assistant receive?

[Current example](turn-language-mix.json) pairs each synthetic user message with the `current_turn_asr` object extracted from the outgoing model request during a mocked conversation. The first turn has 20 words, split 85% Hindi, 10% Bengali and 5% English. The second establishes a change from Hindi to Bengali. [Field definitions](../ADAPTIVE-PAUSES.md#language-handoff) explain how spoken and reply languages can differ.

## Earlier recording before word counts reached the model

In a recorded test, one speaker switched from Bengali to English within a sentence. SraVaani accepted one turn. The website counted **13 Bengali words and 9 English words**. The local model received both languages in one message and an instruction to reply in Bengali. The request contained no language percentages, switch position, age estimate or voice score.

## One sentence in two languages

| Step | What happened | Captured data |
| --- | --- | --- |
| 1. Recognize speech | The previous accepted turn and this one both used Bengali as the main language. The flag `language_changed` stayed false. | [Website fields](mixed-turn.json) |
| 2. Choose a reply language | The conversation service counted the words again. Bengali led with 59.09%. These percentages describe recognized words, not accuracy. | [Selected input fields](preview-input.json) |
| 3. Ask the model | The system message ended with `Reply language: bn`. The user message preserved the recognized words, including the error “windows vis the” for “Windows Vista”. | [Readable request](llm-request.json) · [Exact request body](llm-request-wire.json) |
| 4. Respond | The model classified the tutorial sentence as unrelated to appointments. The website used that result to select a Bengali response. | [Model answer](llm-answer.json) · [Website response](preview-response.json) |

After two voice-reference clips, the third clip passed the caller check. Its accepted transcript and route went to a fresh conversation through the local `/api/dialogue` endpoint. A local relay forwarded the unchanged request body to Qwen2.5 3B Instruct. Both requests returned HTTP 200. The SHA-256 of the original request body is `6d1d65f8df6732fdb601cf7e9c8285fc4096e75dceeb7b74140c7cfc644c86ef`.

This test covered the website's Conversation preview. Direct microphone mode displays speech without automatically asking the model. The [reply preference code](../../playback/reply_preference.py) can ask for a language choice before sending an ambiguous first request. An explicit preference can override word counts.

## Three separate replies

Three recorded excerpts played in one session produced these [turns](three-turns.json). The flag compares the selected language across accepted replies. A change inside one sentence alone does not set it.

| Reply | Main language | `language_changed` | Wait after speech |
| --- | --- | --- | ---: |
| 1 | Bengali | false | 640 ms |
| 2 | English | true | 2,101 ms |
| 3 | Hindi | true | 2,141 ms |

The waits use the incoming audio clock. They exclude the remaining processing and display time. For measured delivery times see the [Bengali timing report](../BENGALI-PAUSES.md).

Download [the single-sentence demo](same-sentence.html) or [the interactive three-turn demo](three-turns.html) using GitHub's **Download raw file** button and open the HTML locally. Both work offline. The examples omit session IDs and personal voice estimates. The original model request contains neither.

## Source credits

The examples contain short ASR outputs from public research recordings. No audio is included. The examples retain recognition errors.

- [OpenSLR 104, MUCS 2021](https://www.openslr.org/104/) supplied Bengali–English clip `206087_2kOUwBdfJbryQQ59_0012` and Hindi–English clip `731203_IfrROqMp8euBDI18_0001`. The adapted excerpts are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [BanSpeech](https://huggingface.co/datasets/nahida39/banspeech) supplied the Bengali interview clip `interview_maasranga_11_d_14`, used under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- [Microsoft NOTSOFAR](https://huggingface.co/datasets/microsoft/NOTSOFAR) supplied the English meeting excerpt `MTG_32000-solo-06`, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
