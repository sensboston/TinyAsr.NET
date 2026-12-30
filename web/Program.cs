using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.JavaScript;
using System.Runtime.Versioning;
using System.Text;

[assembly: SupportedOSPlatform("browser")]

namespace TinyAsr.Web
{
    /// <summary>What the worker (wwwroot/worker.js) calls. Audio arrives as the bytes of 16 kHz float samples.</summary>
    public static partial class Program
    {
        const int Rate = Recognizer.SampleRate;

        static Recognizer recognizer;
        static Transcription transcription;
        static string language;
        static readonly List<float> open = new List<float>();   // audio after the last finished words, for the preview
        static double openFrom;                                 // its start, seconds
        static string openLanguage;                             // its language once there is enough of it to tell

        static void Main() { }

        [JSExport]
        internal static string Load(byte[] model, byte[] vad)
        {
            recognizer = new Recognizer(model, vad);
            return string.Join(",", recognizer.Languages);
        }

        [JSExport]
        internal static void Start(string code, int beam, string terms)
        {
            language = code;
            var phrases = terms.Split(new[] { ',', '\n', ';' }, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Take(64).ToArray();
            transcription = new Transcription(recognizer, code, beam);
            if (phrases.Length > 0) transcription.SetPhrases(phrases);
            open.Clear();
            openFrom = 0;
            openLanguage = null;
        }

        [JSExport]
        internal static void Push(byte[] bytes, bool preview)
        {
            var x = MemoryMarshal.Cast<byte, float>(bytes).ToArray();
            transcription.Push(x, 0, x.Length);
            if (preview) open.AddRange(x);
        }

        [JSExport]
        internal static void Finish() => transcription.Finish();

        /// <summary>The next words, a line "start TAB end TAB word" each; null when more audio is needed.</summary>
        [JSExport]
        internal static string Read()
        {
            var words = transcription.Read();
            if (words == null) return null;
            var s = new StringBuilder();
            foreach (var w in words)
                s.Append(w.Start.ToString("F2", CultureInfo.InvariantCulture)).Append('\t')
                 .Append(w.End.ToString("F2", CultureInfo.InvariantCulture)).Append('\t').Append(w.Text).Append('\n');
            if (words.Count > 0)
            {
                DropOpen(words[words.Count - 1].End + 0.08);
                openLanguage = null;
            }
            return s.ToString();
        }

        /// <summary>A quick guess at the words still being spoken.</summary>
        [JSExport]
        internal static string Preview()
        {
            if (open.Count < Rate / 2) return "";
            var t = new Transcription(recognizer, openLanguage ?? language, 1);
            t.Push(open.ToArray(), 0, open.Count);
            t.Finish();
            string text = string.Join(" ", t.ReadAll().Select(w => w.Text));
            if (text.Length > 0 && open.Count > 4 * Rate) openLanguage = t.Language;
            // silence, or speech too short to tell: the last seconds are kept
            if (text.Length == 0) DropOpen(openFrom + (double)open.Count / Rate - 4);
            return text;
        }

        static void DropOpen(double to)
        {
            int n = Math.Min(open.Count, (int)((to - openFrom) * Rate));
            if (n <= 0) return;
            open.RemoveRange(0, n);
            openFrom += (double)n / Rate;
        }
    }
}
