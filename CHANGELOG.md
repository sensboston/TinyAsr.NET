# Changelog

## Unreleased

- `Transcription.Copy`: the text as if the audio ended now, while the original goes on.
- `Transcription.Cancellation`: stops a recognition.

## 1.1.0

- All the models of tinyasr: the Zapformer encoder, scripts without spaces (`Word.Joined`, `Word.Join`).
- `LiveTranscription`: text while someone is speaking.
- `LanguageDetector` (tinylid) and `Paragraphs` (tinypar).
- `Recognizer.FindPhrases`: names and rare words of a text, to prefer.
- The language can be found out: `"auto"` or a list such as `"ru,en"`; `Transcription.Language`.
- Faster on ARM, in WebAssembly and on x86 without AVX2.
- A demo page.

## 1.0.1

- Package icons. The code is the same.

## 1.0.0

First release: tinyasr (commit c2e03f2) in C# for .NET Framework 4.8, .NET 8 and .NET 10.

- Recognition of recordings and of audio fed in chunks: words with punctuation, capitals and times.
- Greedy and beam search, phrases to prefer, end-of-turn detection, Silero VAD.
- The English, Russian and Ukrainian model as a package.
- AVX2 and AVX-VNNI integer kernels, an exact float mode, several threads.
