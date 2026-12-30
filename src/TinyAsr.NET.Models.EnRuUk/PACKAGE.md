# TinyAsr.NET.Models.EnRuUk

The English, Russian and Ukrainian model of [tinyasr](https://github.com/dkaraush/tinyasr) and the Silero voice
activity detector, for [TinyAsr.NET](https://www.nuget.org/packages/TinyAsr.NET).

```csharp
var recognizer = new Recognizer(EnRuUk.Model(), EnRuUk.Vad());
string text = recognizer.Transcribe(samples, "en");   // or "ru", "uk"
```

The model is licensed under Apache-2.0, Silero VAD under MIT; see THIRD-PARTY-NOTICES.md.
