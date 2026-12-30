# TinyAsr.NET

[![NuGet](https://img.shields.io/nuget/v/TinyAsr.NET)](https://www.nuget.org/packages/TinyAsr.NET)
[![CI](https://github.com/sensboston/TinyAsr.NET/actions/workflows/build.yml/badge.svg)](https://github.com/sensboston/TinyAsr.NET/actions/workflows/build.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Offline speech recognition in pure C#: a port of [tinyasr](https://github.com/dkaraush/tinyasr) by dkaraush, who
designed and trained the models. No native libraries, no ONNX Runtime, no dependencies at all.

**[Try it in the browser](https://sensboston.github.io/TinyAsr.NET/)**: the same C# compiled to WebAssembly, nothing is sent anywhere.

- **.NET Framework 4.8**, .NET 8 and .NET 10
- words with punctuation, capitals and times; sentence ends found by the model
- English, Russian and Ukrainian in one 34 MB model; [all the other models of tinyasr](#other-languages) work too
- live text while someone is speaking
- language detection, paragraphs
- phrases to prefer: names, terms, also picked from a text
- audio of any length, fed whole or in chunks

## Use

```
dotnet add package TinyAsr.NET
dotnet add package TinyAsr.NET.Models.EnRuUk
```

```csharp
using TinyAsr;
using TinyAsr.Models;

var recognizer = new Recognizer(EnRuUk.Model(), EnRuUk.Vad());      // once; can be shared by threads

float[] samples = ...;                                              // 16 kHz, mono, -1..1
string text = recognizer.Transcribe(samples, "en");
```

Words with times, from audio that arrives in chunks:

```csharp
var t = new Transcription(recognizer, "ru");
t.SetPhrases(new[] { "NuGet", "GitHub" });

t.Push(chunk, 0, chunk.Length);                                     // repeat; Read returns null until a phrase is over
foreach (Word w in t.ReadAll()) Console.WriteLine($"{w.Start:F2} {w.Text}");

t.Finish();
foreach (Word w in t.ReadAll()) Console.WriteLine($"{w.Start:F2} {w.Text}");
```

The language is one of the model's, several to choose from, the likelier first (`"ru,en"`), or `"auto"`, any of them.
The choice is made for each piece of speech between pauses, so the speaker may switch; `Transcription.Language` tells
the last one. It takes up to twice the time. English is told from Russian and Ukrainian reliably; Russian and Ukrainian
are sometimes confused, and a single short word may be too little to go by. Give the language when it is known.

`beam: 1` selects greedy search: faster, slightly less accurate.
`Recognizer.Threads` limits the threads of one recognition.

The model can also be loaded from files, plain or gzipped: `Recognizer.Load("en-ru-uk.tzf.gz", "silero_vad.onnx.gz")`.

### Live text

`LiveTranscription` shows words while they are said. They may change until their sentence is over:

```csharp
var live = new LiveTranscription(recognizer, "en");
// for every 0.1 s or less from the microphone:
if (live.Push(chunk, 0, chunk.Length))
{
    for (var w = live.Read(); w != null; w = live.Read()) Final(Word.Join(w));      // will not change any more
    Draft(Word.Join(live.Open));                                                    // may still change
}
// at the end: live.Finish(), then Read once more
```

The open sentence is decoded again and again, as often as the CPU allows; `lowCpu: true` does it less often. On .NET
Framework this needs a fast CPU: set `recognizer.Threads = 4`.

### Other languages

The models are files of the [tinyasr repository](https://github.com/dkaraush/tinyasr/tree/main/models), 29 to 38 MB each.
`tools/get-models.sh ja` (or `tools/get-models.ps1 ja`) downloads one and checks it; `all` downloads everything.

am, ar, be, bg-sr-hr-bs-sl-mk, bn, el, en-es-it-pt, en-fa, en-km, en-ru-uk, fa, fr-de, gu-bn-pa-si-or-as, he, hi-mr-ur,
hu-fi-et, id-ms, ja, ka-hy, kk-ky, ko, ku, lt-lv, mn, my, nl-sv-no-da-is-af, pl-cs-sk, ro-sq, ta-te-kn-ml, tg, th-lo, tk,
tr-az, tt-ba, uz, vi, yue, zh

```csharp
var recognizer = Recognizer.Load("models/ja.tzf.gz", "models/silero_vad.onnx.gz");
```

`recognizer.Languages` lists the codes, variants such as `zh-Hant` or `uz-Cyrl` included. Chinese, Korean and Khmer come in
characters or syllables, each with its times: `Word.Join` puts a text together.

### Language detection, paragraphs, phrases from a text

```csharp
// tools/get-models.sh tinylid tinypar
var detector = LanguageDetector.Load("models/tinylid.bin.gz", "models/silero_vad.onnx.gz");     // 78 languages, 4 MB
var language = detector.Detect(samples, recognizer.Languages);                                  // null: no speech

recognizer.Paragraphs = Paragraphs.Load("models/tinypar.tpar.gz");      // "\n\n" among the words of a long text

t.SetPhrases(recognizer.FindPhrases("en", chatMessages, chatTitle));    // rare words and names
```

`"auto"` was tried on `en-ru-uk` only; with other models ask the detector.

## Same results as the original

With `exact: true` the port computes in floats, as the original does with `TINYASR_INT8=0`. The two give the same words
and the same word times:

| Set | Text equal | Word times equal (to 0.01 s) |
| --- | --- | --- |
| Synthetic speech, noise, pauses, cut recordings, phrases | 52 of 52 | 52 of 52 |
| FLEURS, 15 Russian and 20 English recordings | 35 of 35 | 35 of 35 |

(.NET Framework 4.8 and .NET 10, against tinyasr commit c2e03f2.)

The other models, 269 FLEURS recordings with all 38 of them, were compared on .NET 10: every text and every word time is
equal. So are the live text (4 models, 198 updates), the detected languages (47 recordings) and the paragraphs (2 texts).
This says that the port does what the original does, not how well a model knows its language; the authors publish
[their error rates](https://github.com/dkaraush/tinyasr#models).

By default, like the original, .NET 8 and 10 round the input of most layers to 8 bits on CPUs with AVX2. That is almost
twice as fast, but rounding amplifies differences in the last digit of a float, so now and then a word or a word time
differs. The original differs from itself about as often when the volume of the recording changes by a millionth:

| Against the original's default mode | Text equal | Word times equal |
| --- | --- | --- |
| TinyAsr.NET, synthetic set | 51 of 52 | 37 of 52 |
| the original, volume x 1.000001, synthetic set | 51 of 52 | 37 of 52 |
| TinyAsr.NET, FLEURS | 32 of 35 | 26 of 35 |
| the original, volume x 1.000001, FLEURS | 34 of 35 | 27 of 35 |

.NET Framework, and CPUs without AVX2, always compute in floats.

## Speed

Seconds to recognize 76.7 s of speech (9 recordings, beam 4, median of 3 runs), and how many times faster than real time
that is. Every program runs in its default mode.

| CPU | Threads | tinyasr (Rust) | .NET 10 | .NET Framework 4.8 |
| --- | --- | --- | --- | --- |
| Intel N150 (AVX2, AVX-VNNI) | 1 | 3.98 (19x) | 4.31 (18x) | 10.69 (7x) |
| | 4 | 2.16 (35x) | 2.82 (27x) | 5.91 (13x) |
| Core i7-3770 (2012, no AVX2) | 1 | 4.73 (16x) | 9.66 (8x) * | 10.55 (7x) |
| | 4 | 2.06 (37x) | 4.58 (17x) * | 5.00 (15x) |

\* .NET 8

## In the browser

`web` is the demo page: the library in a Web Worker, compiled ahead of time. `web/build.sh` builds it into `web/site`; it
needs `dotnet workload install wasm-tools`. One thread, about 5x faster than real time on a Core i7-6700HQ.

## Build

```
tools/get-models.sh en-ru-uk el tinylid tinypar     # or tools/get-models.ps1; the last three are for the tests
dotnet build -c Release
dotnet test -c Release
```

The sources in `src/TinyAsr.NET` also compile as part of another project (unsafe code and, on .NET Framework, a
reference to System.Numerics are needed). On .NET Framework, `-p:VectorT=true` (or the symbol `TINYASR_VECTOR_T`)
computes 8 floats at a time instead of 4, at the price of `System.Numerics.Vectors.dll` next to the program: 17 to 27 %
less time on a Core i7-6700HQ, 3 to 4 % on an Intel N150.

## License

Apache License 2.0, like the original. See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) for the models, Silero VAD
and the test recordings.
