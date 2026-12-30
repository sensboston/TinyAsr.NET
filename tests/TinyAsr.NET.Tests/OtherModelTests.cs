using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using TinyAsr.Models;
using Xunit;

namespace TinyAsr.Tests
{
    /// <summary>Live recognition, the Zapformer encoder (Greek), language detection, paragraphs, scripts without spaces.</summary>
    public class OtherModelTests
    {
        static readonly string dir = AppDomain.CurrentDomain.BaseDirectory;
        static readonly Lazy<Recognizer> greek = new Lazy<Recognizer>(() => new Recognizer(FileOf("el.tzf.gz"), EnRuUk.Vad(), exact: true));
        static readonly Lazy<Recognizer> russian = new Lazy<Recognizer>(() => new Recognizer(EnRuUk.Model(), EnRuUk.Vad()));

        static byte[] FileOf(string name) => File.ReadAllBytes(Path.Combine(dir, name));

        static string Show(IEnumerable<Word> words)
        {
            return string.Join(" ", words.Select(w => string.Format(CultureInfo.InvariantCulture, "{0}{1}|{2:F2}|{3:F2}", w.Joined ? "~" : "", w.Text, w.Start, w.End)));
        }

        /// <summary>
        /// live.tsv holds what the original showed after every 0.1 s of the recording, with its float kernels and a clock that
        /// stands still: F for final words, O for those still open.
        /// </summary>
        [Fact]
        public void LiveTextIsTheSameAsTheOriginal()
        {
            var x = RecognizerTests.Audio("el1");
            var t = new LiveTranscription(greek.Value, "el") { Clock = () => 0 };
            var lines = new List<string> { "# el1 el" };
            Action<int, bool> show = (at, changed) =>
            {
                for (var w = t.Read(); w != null; w = t.Read()) lines.Add(at + " F " + Show(w));
                if (changed) lines.Add(at + " O " + Show(t.Open));
            };
            for (int i = 0; i * 1600 < x.Length; i++) show(i, t.Push(x, i * 1600, Math.Min(1600, x.Length - i * 1600)));
            show(999999, t.Finish());
            Assert.Equal(File.ReadAllLines(Path.Combine(dir, "live.tsv"), Encoding.UTF8), lines);
        }

        [Fact]
        public void LiveWordsBecomeFinal()
        {
            var x = RecognizerTests.Audio("ru2+_4+ru3");
            var t = new LiveTranscription(russian.Value, "ru", lowCpu: true);
            var final = new List<Word>();
            bool opened = false, early = false;
            for (int at = 0; at < x.Length; at += 1000)
            {
                t.Push(x, at, Math.Min(1000, x.Length - at));
                opened |= t.Open.Count > 0;
                for (var w = t.Read(); w != null; w = t.Read()) final.AddRange(w);
                early |= final.Count > 0;
            }
            Assert.True(opened && early);
            t.Finish();
            for (var w = t.Read(); w != null; w = t.Read()) final.AddRange(w);
            Assert.Empty(t.Open);
            Assert.Contains("взгляды Аристотеля", Word.Join(final));
            Assert.EndsWith("за церемонией.", Word.Join(final));
            Assert.Throws<InvalidOperationException>(() => t.Push(x, 0, 10));
        }

        [Theory]
        [InlineData("ru2", "ru")]
        [InlineData("en5", "en")]
        [InlineData("el1", "el")]
        public void DetectsTheLanguage(string audio, string language)
        {
            var d = new LanguageDetector(FileOf("tinylid.bin.gz"), EnRuUk.Vad());
            var x = RecognizerTests.Audio(audio);
            Assert.Equal(language, d.Detect(x).Code);
            Assert.Equal(language + "-X", d.Detect(x, new[] { "ja", language + "-X" }).Code);
            Assert.Null(d.Detect(new float[32000]));
        }

        [Fact]
        public void SplitsIntoParagraphs()
        {
            var r = new Recognizer(EnRuUk.Model(), EnRuUk.Vad()) { Paragraphs = new Paragraphs(FileOf("tinypar.tpar.gz")) };
            var x = RecognizerTests.Audio("en0+_1+en4+_1+en5+_1+en0+_1+en4+_1+en5");
            string text = r.Transcribe(x, "en", 1);
            Assert.Contains("\n\n", text);
            Assert.DoesNotContain(" \n", text);
            Assert.DoesNotContain("\n ", text);
            Assert.Equal(new Recognizer(EnRuUk.Model(), EnRuUk.Vad()).Transcribe(x, "en", 1), text.Replace("\n\n", " ").Replace("\n", " "));
        }

        [Fact]
        public void FindsNamesInAText()
        {
            var found = russian.Value.FindPhrases("en", "We deployed Kubernetes to the server and asked Zelenograd about it.", "Pavel Durov");
            Assert.Contains("Kubernetes", found);
            Assert.Contains("Zelenograd", found);
            Assert.Contains("Pavel Durov", found);
            Assert.DoesNotContain("the", found);
        }

        [Theory]
        [InlineData(Units.Character, "我用iPhone，好。", "我 用 iPhone， 好。")]
        [InlineData(Units.Character, "hello", "hello")]
        [InlineData(Units.KhmerSyllable, "សួស្តី", "សួ ស្តី")]
        [InlineData(Units.Word, "我用", "我用")]
        internal void ScriptsWithoutSpaces(Units units, string word, string parts)
        {
            var draft = Words.FromTokens(new[] { "\u2581" + word }, new List<Token> { new Token() });
            var ws = Words.Timed(draft, 0, f => null, new Language { Code = "xx", Units = units });
            Assert.Equal(parts, string.Join(" ", ws.Select(w => w.Text)));
            Assert.Equal(word, Word.Join(ws));
        }

        [Fact]
        public void DamagedFilesAreRejected()
        {
            Assert.Throws<InvalidDataException>(() => new Paragraphs(new byte[100]));
            Assert.Throws<InvalidDataException>(() => new LanguageDetector(new byte[100], EnRuUk.Vad()));
        }
    }
}
