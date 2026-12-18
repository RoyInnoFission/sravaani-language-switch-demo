# The ASR diagram in simple English

[Open the diagram and explanations together](Workflow.html)

## The whole workflow

![The whole workflow](workflow.svg)

1. **A · You speak into the microphone**

   This is where your voice enters when you speak into the website. The browser turns the sound into small pieces that the program can read.

2. **B · A caller speaks on the phone**

   This is where a caller’s voice enters during a phone call. It sends the caller’s sound to the speech program.

3. **Receive sound from the website**

   This receives sound from the website and keeps track of your recording. It sends each piece of sound to the next step.

4. **Receive sound from the phone call**

   This does the same job for phone calls. If the caller and the bot have separate audio tracks, it can select the caller’s track.

5. **Keep listening and organize the reply**

   This keeps the steps working together while sound arrives. It tracks the current reply and collects the words and checks needed to finish it.

6. **Record quiet moments**

   This records when the sound becomes very quiet and how long the quiet lasts. A quiet moment by itself does not mean that you have finished speaking.

7. **Find speech and work out the words**

   Silero checks which parts sound like speech. SraVaani then listens to the sound and works out the likely letters and words.

8. **Extra word check · NeMo**

   This can help the program recognize words from a special list, such as doctor names. The default list is empty, so this step is currently off.

9. **Choose the language and write the words**

   This works out whether you are speaking English, Hindi or Bengali and chooses a possible transcript. On the test website, it also makes the writing follow the detected language.

10. **Show words as you speak**

   This shows words while you are still speaking. The words can change as the program hears more of your sentence.

11. **Have you finished speaking?**

   This tries to decide whether you have finished your reply or are just taking a breath. It looks at the pause and the words you have spoken.

12. **Check whose voice it is**

   This compares voices and checks whether people may be speaking at the same time. In Direct microphone mode it only shows checks. In filtering mode it can help block a reply.

13. **Let the reply through or block it**

   This decides whether a finished reply can continue. When voice filtering is on, a reply can be held if the voice check does not pass.

14. **Explain a blocked reply**

   This shows why a reply was blocked. That reply is not added to the accepted transcript.

15. **Check the finished words once more**

   This prepares the finished text for the reply. When suitable, another speech model checks the wording before the text is shown.

16. **Add extra details**

   This adds extra information, such as an estimated age, sound quality and possible names. These checks can finish after the words appear. Loudspeaker status needs a report from the phone.

17. **Show the results on the website**

   This shows your words, finished replies, turn endings and extra information on the page. You can also download the recorded results.

18. **Let the connected phone bot answer**

   For a connected phone bot, accepted words can go to the assistant. The assistant decides what to do and prepares a spoken answer. The normal microphone test page does not automatically send replies to the booking assistant.


## The NeMo word check

![The NeMo word check](nemo.svg)

1. **1 · Make a special word list**

   This is the special word list. You can put names or phrases here that the program should pay extra attention to. The default list has no words yet.

2. **2 · Read the list when the program starts**

   When the program starts, it reads the word list. If the list is empty, it skips this extra check.

3. **3 · Listen to the recording first**

   SraVaani listens to the recording first. It produces possible letters and words for NeMo to check.

4. **4 · NeMo looks for the listed words**

   NeMo looks for words from the special list in what SraVaani heard. A word must have enough support in the sound before it can be used.

5. **5a · Keep the usual transcript**

   If NeMo is off or finds no matching word, the program continues with the usual transcript.

6. **5b · Use the listed spelling**

   If NeMo finds a supported match, it puts the preferred spelling into the transcript. The result also records which listed word was used.

7. **What the test showed**

   The extra check worked when tested with a temporary word list. It recognized the Hindi word आपके. Your default word list was left empty, so the feature stays off in the normal setup.
