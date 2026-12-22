# Partial speaker coverage in the local microphone demo

Clean matching windows covering at least half the detected speech duration now allow provisional previews and inline review of overlap or incomplete evidence. Previously every window had to pass. Clean mismatches veto this path. Skipped or mixed windows count towards duration without adding matching evidence. Partial turns stay outside caller copy. The text spans the turn and can include other voices.

The original verification scores, enrollment criteria, full-match requirement and VoxLock routing remain unchanged. Office diagnostics include the matched percentage after vetoes and aligned input and routed RMS levels in PCM units over the most recent half-second since activation. They cannot identify a speaker or prove intelligibility.

A local Edge run of benchmarks.studio_browser with fictional English speech completed seven clean turns and the short reply after competition. Two of three overlap cases showed partial turns and one remained a conflict. No overlap case became a full match. The background-only control still produced one false full match of 30 words, also observed with the previous version. No raw samples bypassed extraction after activation. These results measure display behavior only. Human Bengali retention and background protection remain unresolved.
