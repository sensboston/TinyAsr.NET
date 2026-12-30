using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;

namespace TinyAsr
{
    /// <summary>A recognized word with its punctuation and times in seconds from the start of the audio.</summary>
    public sealed class Word
    {
        internal Word(string text, float start, float end, bool joined = false)
        {
            Joined = joined;
            Text = text;
            Start = start;
            End = end;
        }

        /// <summary>The word as written, punctuation included.</summary>
        public string Text { get; }
        /// <summary>Start, seconds.</summary>
        public float Start { get; }
        /// <summary>End, seconds.</summary>
        public float End { get; }
        /// <summary>
        /// Written without a space before it. In scripts without spaces a word is a character or a syllable; see <see cref="Join"/>.
        /// </summary>
        public bool Joined { get; }

        /// <summary>The words as a text.</summary>
        public static string Join(IEnumerable<Word> words)
        {
            var s = new StringBuilder();
            foreach (var w in words)
            {
                if (s.Length > 0 && !w.Joined) s.Append(' ');
                s.Append(w.Text);
            }
            return s.ToString();
        }

        /// <inheritdoc/>
        public override string ToString() => Text;
    }

    /// <summary>
    /// Speech recognition with a tinyasr model. A loaded recognizer is read-only and can serve several transcriptions,
    /// also at the same time on different threads.
    /// </summary>
    public sealed class Recognizer
    {
        /// <summary>Sample rate of all audio: 16 kHz, mono, samples in -1..1.</summary>
        public const int SampleRate = 16000;
        /// <summary>Beam width used unless another one is asked for; 1 is greedy search, the fastest.</summary>
        public const int DefaultBeam = 4;

        internal readonly Model Model;
        internal readonly Vad Vad;

        /// <summary>Loads from the content of a .tzf model and of silero_vad.onnx, plain or gzipped.</summary>
        /// <param name="model">The .tzf file.</param>
        /// <param name="vad">The silero_vad.onnx file.</param>
        /// <param name="exact">
        /// Compute in floats throughout. By default the input of most layers is rounded to 8 bits, which is much faster;
        /// that needs .NET 8 or later and AVX2, everything else always computes in floats.
        /// </param>
        public Recognizer(byte[] model, byte[] vad, bool exact = false)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (vad == null) throw new ArgumentNullException(nameof(vad));
            Model = new Model(new ModelFile(Unpack(model)) { Integer = !exact });
            Vad = new Vad(Unpack(vad));
            Threads = Math.Max(1, Math.Min(4, Environment.ProcessorCount / 2));
        }

        /// <summary>Loads from files, plain or gzipped.</summary>
        public static Recognizer Load(string modelPath, string vadPath, bool exact = false)
        {
            return new Recognizer(File.ReadAllBytes(modelPath), File.ReadAllBytes(vadPath), exact);
        }

        internal static byte[] Unpack(byte[] b)
        {
            if (b.Length < 2 || b[0] != 0x1f || b[1] != 0x8b) return b;
            using (var z = new GZipStream(new MemoryStream(b), CompressionMode.Decompress))
            using (var o = new MemoryStream(b.Length + b.Length / 2))
            {
                z.CopyTo(o);
                return o.ToArray();
            }
        }

        /// <summary>Most threads one recognition uses. The result does not depend on it.</summary>
        public int Threads { get; set; }

        /// <summary>The language to ask for to have it found out for each piece of speech from pause to pause.</summary>
        public const string AnyLanguage = "auto";

        /// <summary>Codes of the languages the model recognizes.</summary>
        public IReadOnlyList<string> Languages => Model.Languages.Select(l => l.Code).ToArray();

        /// <summary>One language, a list to choose from ("ru,en") or "auto": all of them.</summary>
        internal int[] FindLanguages(string codes)
        {
            if (string.Equals((codes ?? "").Trim(), AnyLanguage, StringComparison.OrdinalIgnoreCase)) return Enumerable.Range(0, Model.Languages.Length).ToArray();
            return (codes ?? "").Split(',').Select(FindLanguage).Distinct().ToArray();
        }

        internal int FindLanguage(string code)
        {
            string c = (code ?? "").Trim().Replace('_', '-');
            var all = Languages;
            for (int i = 0; i < all.Count; i++)
                if (string.Equals(all[i].Replace('_', '-'), c, StringComparison.OrdinalIgnoreCase)) return i;
            for (int i = 0; i < all.Count; i++)
                if (string.Equals(all[i].Split('-', '_')[0], c, StringComparison.OrdinalIgnoreCase)) return i;
            throw new ArgumentException("the model recognizes one of: " + string.Join(", ", all) + "; got '" + code + "'", nameof(code));
        }

        /// <summary>
        /// Splits long texts into paragraphs, which then show up among the words of a <see cref="Transcription"/> as line
        /// breaks; null (the default): no paragraphs. Set it before the recognizer is used.
        /// </summary>
        public Paragraphs Paragraphs { get; set; }

        /// <summary>
        /// Names and rare words of a text the speech may be about (a chat, a document), to pass to SetPhrases: those the
        /// model has to spell from pieces.
        /// </summary>
        /// <param name="language">The language of the recognition.</param>
        /// <param name="text">The text.</param>
        /// <param name="title">Names that count for more, such as the title of the chat; may be null.</param>
        /// <param name="most">How many phrases at most.</param>
        public IReadOnlyList<string> FindPhrases(string language, string text, string title = null, int most = PhraseGraph.MaxPhrases)
        {
            return Model.FindPhrases(FindLanguage(language), new[] { new KeyValuePair<string, float>(title ?? "", 2f), new KeyValuePair<string, float>(text ?? "", 1f) }, most);
        }

        /// <summary>The text of a finished recording.</summary>
        /// <param name="audio">16 kHz mono samples in -1..1.</param>
        /// <param name="language">One of <see cref="Languages"/>, several to choose from, the likelier first ("ru,en"), or "auto".</param>
        /// <param name="beam">Beam width; 1 is greedy search.</param>
        /// <param name="phrases">Names and terms to prefer (used by beam search only).</param>
        public string Transcribe(float[] audio, string language, int beam = DefaultBeam, IEnumerable<string> phrases = null)
        {
            var t = new Transcription(this, language, beam);
            if (phrases != null) t.SetPhrases(phrases);
            t.Push(audio, 0, audio.Length);
            t.Finish();
            return Word.Join(t.ReadAll());
        }
    }
}
