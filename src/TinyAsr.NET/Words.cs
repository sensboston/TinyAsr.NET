using System;
using System.Collections.Generic;
using System.Linq;

namespace TinyAsr
{
    /// <summary>A word being put together, with the times (s) of its first, last and last spoken token.</summary>
    internal sealed class Draft
    {
        public string Text;
        public double First, Last, LastSpoken;
    }

    /// <summary>Tokens to words, sentence ends, capitals and quotes.</summary>
    internal static class Words
    {
        /// <summary>The model's end-of-utterance token: not text.</summary>
        public const int EndOfTurn = 12;

        /// <summary>How late the model writes a word after its sound (s).</summary>
        const double Lag = 0.32;

        const char WordStart = '\u2581';

        public static List<Draft> FromTokens(string[] pieces, List<Token> tokens)
        {
            var r = new List<Draft>();
            foreach (var k in tokens)
            {
                if (k.Id == EndOfTurn) continue;
                string p = pieces[k.Id];
                double t = k.Frame * 0.04;
                if (r.Count > 0 && (p.Length == 0 || p[0] != WordStart))
                {
                    var w = r[r.Count - 1];
                    w.Text += p;
                    w.Last = t;
                    if (p.Any(char.IsLetterOrDigit)) w.LastSpoken = t;
                }
                else r.Add(new Draft { Text = p.Replace(WordStart.ToString(), ""), First = t, Last = t, LastSpoken = t });
            }
            r.RemoveAll(w => w.Text.Length == 0);
            return r;
        }

        /// <summary>
        /// Word times: a word ends at its last token and begins where the previous one ended, without the silence at
        /// both ends. voiced: the VAD flag of a 40 ms frame, null when not known.
        /// </summary>
        public static List<Word> Timed(List<Draft> ws, double from, Func<long, bool?> voiced, Language lang)
        {
            var span = new long[ws.Count, 2];
            for (int i = 0; i < ws.Count; i++)
            {
                long a = Math.Max(Round((ws[i].First - Lag) / 0.04), Round(from / 0.04));
                long b = Math.Max(Round((Math.Max(ws[i].LastSpoken, ws[i].First) + 0.04 - Lag) / 0.04), a + 1);
                while (b - a > 1 && voiced(a) == false) a++;
                while (b - a > 1 && voiced(b - 1) == false) b--;
                span[i, 0] = a;
                span[i, 1] = b;
                from = b * 0.04;
                if (i > 0 && a - span[i - 1, 1] <= 3) span[i - 1, 1] = a;       // no flicker between close words
            }
            return ws.Select((w, i) => new Word(ShowQuotes(w.Text, lang), (float)(span[i, 0] * 0.04), (float)(span[i, 1] * 0.04))).ToList();
        }

        static long Round(double v) => (long)Math.Round(v, MidpointRounding.AwayFromZero);

        /// <summary>The word's audio stopped at t, before the model would have written it: it counts as written then.</summary>
        public static void HeardUntil(Draft w, double t) => w.LastSpoken = Math.Max(w.LastSpoken, t + Lag - 0.04);

        /// <summary>Whether at least half of the letters are Latin; true when there are none.</summary>
        public static bool InLatin(string s) => s.Count(c => char.IsLetter(c) && c < 0x250) * 2 >= s.Count(char.IsLetter);

        public static bool EndsSentence(string w, Language lang)
        {
            if (w.Length > 0 && (w[w.Length - 1] == '"' || w[w.Length - 1] == '»')) w = w.Substring(0, w.Length - 1);
            if (w.Length == 0) return false;
            char c = w[w.Length - 1];
            return ".?!…។؟".IndexOf(c) >= 0 || lang.Ends.IndexOf(c) >= 0;
        }

        public static string TrimTrail(string w, Language lang) => w.TrimEnd((",;:—–-،؛" + lang.Trim).ToCharArray());

        /// <summary>A last word that may still be closed: no . ? ! or a plain full stop.</summary>
        public static bool IsOpen(string w, Language lang)
        {
            return !EndsSentence(w, lang) || (w.EndsWith(lang.FullStop, StringComparison.Ordinal) && !w.EndsWith("...", StringComparison.Ordinal));
        }

        public static string Close(string w, bool finished, Language lang)
        {
            return TrimTrail(w.TrimEnd(lang.FullStop.ToCharArray()), lang) + (finished ? lang.FullStop : "...");
        }

        static string ShowQuotes(string w, Language lang)
        {
            return lang.OpenQuote == null ? w : w.Replace("«", lang.OpenQuote).Replace("»", lang.CloseQuote);
        }

        /// <summary>The first letter in upper case (not after a digit: "20th").</summary>
        public static string Capitalize(string w)
        {
            for (int i = 0; i < w.Length; i++)
                if (char.IsLetterOrDigit(w[i]))
                    return char.IsLetter(w[i]) ? w.Substring(0, i) + char.ToUpperInvariant(w[i]) + w.Substring(i + 1) : w;
            return w;
        }

        /// <summary>
        /// Keeps only quotes that pair up. The model often picks the wrong direction, so a mark in front of a word
        /// opens and one after it closes.
        /// </summary>
        public static List<Draft> BalanceQuotes(List<Draft> ws)
        {
            var open = new Stack<int>();
            for (int i = 0; i < ws.Count; i++)
            {
                string w = ws[i].Text;
                int a = 0, b = w.Length;
                while (a < w.Length && !char.IsLetterOrDigit(w[a])) a++;
                w = w.Substring(0, a).Replace('»', '«') + w.Substring(a);
                while (b > 0 && !char.IsLetterOrDigit(w[b - 1])) b--;
                w = w.Substring(0, b) + w.Substring(b).Replace('«', '»');
                var kept = new System.Text.StringBuilder();
                foreach (char c in w)
                {
                    if (c == '«') open.Push(i);
                    else if (c == '»')
                    {
                        if (open.Count == 0) continue;
                        open.Pop();
                    }
                    kept.Append(c);
                }
                ws[i].Text = kept.ToString();
            }
            foreach (int i in open)
            {
                int k = ws[i].Text.LastIndexOf('«');
                if (k >= 0) ws[i].Text = ws[i].Text.Remove(k, 1);
            }
            ws.RemoveAll(w => w.Text.Length == 0);
            return ws;
        }
    }
}
