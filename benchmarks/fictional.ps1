# Optional synthetic test only. Run in Windows PowerShell from the repo root.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$dir = New-Item -Path '.local-demo/fictional' -ItemType Directory -Force
$caller = New-Object System.Speech.Synthesis.SpeechSynthesizer
$caller.SelectVoice("Microsoft Zira Desktop")
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
$i=0
try {
    foreach ($sentence in @("I would like to arrange a new appointment for my annual checkup next week at the clinic on the other side of town.","I am available next Tuesday in the afternoon after three.","Could I please see the doctor at ten tomorrow morning?","Yes.","Actually I can come in on Thursday morning instead.","My appointment is for next Monday.","I will bring my old reports with me.","Can you tell me the opening hours?","Thank you very much.")) {
        $caller.SetOutputToWaveFile((Join-Path $dir.FullName "test$i.wav"),$format)
        $caller.Speak($sentence)
        $caller.SetOutputToNull()
        $i++
    }
} finally {
    $caller.Dispose()
}
$other = [Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]::new()
if ($other.Voice.DisplayName -ne "Microsoft Heera") { throw "Fixture requires Heera as the existing default. Do not change system settings." }
$async = $other.SynthesizeTextToStreamAsync("The train leaves the station at four and the travelers will arrive in the city after sunset. They will visit a gallery and the park near the river.")
$method = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq "AsTask" -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetGenericArguments().Count -eq 1 } | Select-Object -First 1
$task = $method.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]).Invoke($null,@($async))
$task.Wait()
$stream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($task.Result)
$file = [System.IO.File]::Create((Join-Path $dir.FullName 'other.wav'))
try { $stream.CopyTo($file) } finally { $file.Dispose(); $stream.Dispose(); $other.Dispose() }
