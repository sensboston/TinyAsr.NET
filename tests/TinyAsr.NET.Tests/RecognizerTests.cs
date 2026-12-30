using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TinyAsr.Models;
using Xunit;

namespace TinyAsr.Tests
{
    public class RecognizerTests
    {
        static readonly Lazy<Recognizer> shared = new Lazy<Recognizer>(() => new Recognizer(EnRuUk.Model(), EnRuUk.Vad()));
        static readonly Lazy<Recognizer> exact = new Lazy<Recognizer>(() => new Recognizer(EnRuUk.Model(), EnRuUk.Vad(), exact: true));
        static readonly string dir = AppDomain.CurrentDomain.BaseDirectory;

        #region Audio

        /// <summary>Parts joined by "+": a file, a file cut to some seconds (name:5) or silence (_2.5).</summary>
        internal static float[] Audio(string recipe)
        {
            var all = new List<float>();
            foreach (string part in recipe.Split('+'))
            {
                if (part[0] == '_')
                {
                    all.AddRange(new float[(int)(Number(part.Substring(1)) * 16000)]);
                    continue;
                }
                var p = part.Split(':');
                var x = ReadWav(Path.Combine(dir, "audio", p[0] + ".wav"));
                all.AddRange(p.Length == 1 ? x : x.Take((int)(Number(p[1]) * 16000)));
            }
            return all.ToArray();
        }

        static double Number(string s) => double.Parse(s, CultureInfo.InvariantCulture);

        static float[] ReadWav(string path)
        {
            var b = File.ReadAllBytes(path);
            int p = 12;
            while (Encoding.ASCII.GetString(b, p, 4) != "data") p += 8 + BitConverter.ToInt32(b, p + 4);
            var x = new float[BitConverter.ToInt32(b, p + 4) / 2];
            for (int i = 0; i < x.Length; i++) x[i] = BitConverter.ToInt16(b, p + 8 + 2 * i) / 32768f;
            return x;
        }

        static string Show(IEnumerable<Word> words)
        {
            return string.Join(" ", words.Select(w => string.Format(CultureInfo.InvariantCulture, "{0}|{1:F2}|{2:F2}", w.Text, w.Start, w.End)));
        }

        #endregion

        public static IEnumerable<object[]> Expected()
        {
            foreach (string line in File.ReadAllLines(Path.Combine(dir, "expected.tsv"), Encoding.UTF8))
                if (line.Length > 0) yield return line.Split('\t').Cast<object>().ToArray();
        }

        [Fact]
        public void CanBeCancelled()
        {
            var x = Audio("ru2");
            var t = new Transcription(exact.Value, "ru") { Cancellation = new System.Threading.CancellationToken(true) };
            t.Push(x, 0, x.Length);
            t.Finish();
            Assert.Throws<OperationCanceledException>(() => t.ReadAll().Count());
            Assert.NotEmpty(Run(exact.Value, "ru2", "ru", "1", ""));     // the next one is not affected
        }

        /// <summary>A copy finished early changes nothing in the transcription it was made from.</summary>
        [Fact]
        public void CopyGoesOnByItself()
        {
            var x = Audio("ru2+_1+ru3");
            Transcription t = new Transcription(exact.Value, "ru"), plain = new Transcription(exact.Value, "ru");
            List<Word> words = new List<Word>(), expected = new List<Word>();
            for (int at = 0; at < x.Length; at += 32000)
            {
                t.Push(x, at, Math.Min(32000, x.Length - at));
                words.AddRange(t.ReadAll());
                plain.Push(x, at, Math.Min(32000, x.Length - at));
                expected.AddRange(plain.ReadAll());
                var c = t.Copy();
                c.Finish();
                c.ReadAll().Count();
            }
            var last = t.Copy();
            last.Finish();
            string early = Show(last.ReadAll());
            t.Finish();
            var rest = t.ReadAll().ToList();
            Assert.Equal(Show(rest), early);
            plain.Finish();
            Assert.Equal(Show(expected.Concat(plain.ReadAll())), Show(words.Concat(rest)));
        }

        [Theory]
        [InlineData("ru1", "auto", "ru")]
        [InlineData("en5", "auto", "en")]
        [InlineData("en5", "en,ru", "en")]
        [InlineData("en0", "ru, en", "en")]
        [InlineData("ru2", "en,ru", "ru")]
        [InlineData("ru2", "ru,uk", "ru")]
        public void FindsTheLanguage(string audio, string among, string language)
        {
            var t = new Transcription(shared.Value, among);
            var x = Audio(audio);
            t.Push(x, 0, x.Length);
            t.Finish();
            string text = string.Join(" ", t.ReadAll().Select(w => w.Text));
            Assert.Equal(language, t.Language);
            Assert.Equal(shared.Value.Transcribe(x, language), text);
        }

        [Fact]
        public void FindsTheLanguageOfEachPiece()
        {
            string text = shared.Value.Transcribe(Audio("ru2+_4+en4+_4+ru3"), "auto");
            Assert.Contains("взгляды Аристотеля", text);
            Assert.Contains("think about them as dinosaurs", text);
            Assert.EndsWith("за церемонией.", text);
        }

        /// <summary>expected.tsv holds the output of the original library running its float kernels (TINYASR_INT8=0).</summary>
        [Theory]
        [MemberData(nameof(Expected))]
        public void SameWordsAndTimesAsTheOriginal(string audio, string language, string beam, string phrases, string words)
        {
            Assert.Equal(words, Show(Run(exact.Value, audio, language, beam, phrases)));
        }

        /// <summary>
        /// Rounded activations may move a word by some frames; on these recordings the words themselves stay the same.
        /// </summary>
        [Theory]
        [MemberData(nameof(Expected))]
        public void SameWordsByDefault(string audio, string language, string beam, string phrases, string words)
        {
            var expected = words.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries).Select(w => w.Split('|')[0]);
            Assert.Equal(expected, Run(shared.Value, audio, language, beam, phrases).Select(w => w.Text));
        }

        static List<Word> Run(Recognizer r, string audio, string language, string beam, string phrases)
        {
            var t = new Transcription(r, language, int.Parse(beam));
            if (phrases.Length > 0) t.SetPhrases(phrases.Split(';'));
            var x = Audio(audio);
            t.Push(x, 0, x.Length);
            t.Finish();
            return t.ReadAll().ToList();
        }

        [Fact]
        public void ChunksGiveTheSameAsTheWhole()
        {
            var x = Audio("ru2+_4+ru3+_4+ru1");
            var whole = new Transcription(shared.Value, "ru");
            whole.Push(x, 0, x.Length);
            whole.Finish();
            var chunked = new Transcription(shared.Value, "ru");
            var words = new List<Word>();
            for (int at = 0; at < x.Length; at += 3333)
            {
                chunked.Push(x, at, Math.Min(3333, x.Length - at));
                words.AddRange(chunked.ReadAll());
            }
            Assert.NotEmpty(words);     // the first phrases are ready before the end
            chunked.Finish();
            words.AddRange(chunked.ReadAll());
            var expected = whole.ReadAll().ToList();
            Assert.Equal(expected.Select(w => w.Text), words.Select(w => w.Text));
            // silence is dropped as it arrives, so a piece may start a little elsewhere (as in the original)
            for (int i = 0; i < words.Count; i++) Assert.InRange(Math.Abs(expected[i].Start - words[i].Start), 0, 0.3);
        }

        [Fact]
        public void ThreadsDoNotChangeTheResult()
        {
            var r = new Recognizer(EnRuUk.Model(), EnRuUk.Vad());
            var x = Audio("en5");
            r.Threads = 1;
            string one = r.Transcribe(x, "en");
            r.Threads = 4;
            Assert.Equal(one, r.Transcribe(x, "en"));
        }

        [Fact]
        public void OneRecognizerServesSeveralThreads()
        {
            float[] ru = Audio("ru2"), en = Audio("en4");
            string a = shared.Value.Transcribe(ru, "ru"), b = shared.Value.Transcribe(en, "en");
            Parallel.For(0, 6, i => Assert.Equal(i % 2 == 0 ? a : b, shared.Value.Transcribe(i % 2 == 0 ? ru : en, i % 2 == 0 ? "ru" : "en")));
        }

        [Fact]
        public void TinyInputsAreEmpty()
        {
            foreach (int n in new[] { 0, 1, 100, 511, 640, 5000 }) Assert.Equal("", shared.Value.Transcribe(new float[n], "en"));
        }

        [Fact]
        public void Languages()
        {
            Assert.Equal(new[] { "en", "ru", "uk" }, shared.Value.Languages);
            Assert.Throws<ArgumentException>(() => new Transcription(shared.Value, "de"));
        }

        [Fact]
        public void PushAfterFinishThrows()
        {
            var t = new Transcription(shared.Value, "en");
            t.Finish();
            Assert.Throws<InvalidOperationException>(() => t.Push(new float[10], 0, 10));
            Assert.Null(t.Read());
        }

        [Fact]
        public void DamagedFilesAreRejected()
        {
            Assert.Throws<InvalidDataException>(() => new Recognizer(new byte[100], EnRuUk.Vad()));
            byte[] model;
            using (var z = new System.IO.Compression.GZipStream(new MemoryStream(EnRuUk.Model()), System.IO.Compression.CompressionMode.Decompress))
            using (var o = new MemoryStream())
            {
                z.CopyTo(o);
                model = o.ToArray();
            }
            foreach (int n in new[] { 3, 4, 50, 5000, 1000000, model.Length - 10 })
                Assert.Throws<InvalidDataException>(() => new Recognizer(model.Take(n).ToArray(), EnRuUk.Vad()));
            Assert.Throws<InvalidDataException>(() => new Recognizer(model, EnRuUk.Vad().Take(0).ToArray()));
        }
    }
}
