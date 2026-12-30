using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace TinyAsr
{
    /// <summary>A word being put together, with the times (s) of its first, last and last spoken token.</summary>
    internal sealed class Draft
    {
        public string Text;
        public double First, Last, LastSpoken;
        public List<KeyValuePair<int, double>> Tokens;      // where each token begins in Text, and its time
        public bool Joined;                                 // no space before it

        public Draft With(string text)
        {
            var d = (Draft)MemberwiseClone();
            d.Text = text;
            return d;
        }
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
                if (r.Count > 0 && !StartsWord(p))
                {
                    var w = r[r.Count - 1];
                    w.Tokens.Add(new KeyValuePair<int, double>(w.Text.Length, t));
                    w.Text += p;
                    w.Last = t;
                    if (CodePoints(p).Any(IsSpoken)) w.LastSpoken = t;
                }
                else r.Add(new Draft { Text = p.Replace(WordStart.ToString(), ""), First = t, Last = t, LastSpoken = t, Tokens = new List<KeyValuePair<int, double>> { new KeyValuePair<int, double>(0, t) } });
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
            ws = Split(ws, lang.Units);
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
            return ws.Select((w, i) => new Word(ShowQuotes(w.Text, lang), (float)(span[i, 0] * 0.04), (float)(span[i, 1] * 0.04), w.Joined)).ToList();
        }

        static long Round(double v) => (long)Math.Round(v, MidpointRounding.AwayFromZero);

        public static bool StartsWord(string piece) => piece.Length > 0 && piece[0] == WordStart;

        /// <summary>
        /// The frames a .. b - 1 the model should hear: silence before the first speech cut to 1 s, pauses over 1.6 s to
        /// 0.8 + 0.8 s.
        /// </summary>
        public static List<int> Audible(int a, int b, Func<int, bool> voiced)
        {
            var map = new List<int>();
            bool lead = true;
            for (int i = a; i < b;)
            {
                if (voiced(i))
                {
                    lead = false;
                    map.Add(i++);
                    continue;
                }
                int j = i;
                while (j < b && !voiced(j)) j++;
                for (int k = i; k < j; k++)
                {
                    bool keep = lead && j < b ? j - k <= 25 : lead ? j - k <= 25 || k - i < 20 : j - i <= 40 || k - i < 20 || j - k <= 20;
                    if (keep) map.Add(k);
                }
                i = j;
            }
            return map;
        }

        /// <summary>The word before the longest pause, -1 when there is none.</summary>
        public static int LongestPause(List<Draft> ws)
        {
            int j = -1;
            double longest = 0;
            for (int i = 0; i + 1 < ws.Count; i++)
                if (ws[i + 1].First - ws[i].Last > longest)
                {
                    longest = ws[i + 1].First - ws[i].Last;
                    j = i;
                }
            return j;
        }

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
            if (lang.Code == "km") return false;        // its messages end without a mark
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
                if (IsSpoken(w, i))
                    return char.IsLetter(w[i]) ? w.Substring(0, i) + char.ToUpperInvariant(w[i]) + w.Substring(i + 1) : w;
            return w;
        }

        #region Characters

        public static IEnumerable<int> CodePoints(string s)
        {
            for (int i = 0; i < s.Length; i++)
                yield return char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]) ? char.ConvertToUtf32(s[i], s[++i]) : s[i];
        }

        /// <summary>The characters of a string, two UTF-16 units kept together where they are one.</summary>
        public static string[] Characters(string s) => CodePoints(s).Select(Text).ToArray();

        static string Text(int c) => c > 0xffff ? char.ConvertFromUtf32(c) : ((char)c).ToString();

        /// <summary>Lower case, letters and digits only: to compare words.</summary>
        public static string Normalize(string w) => string.Concat(CodePoints(w.ToLowerInvariant()).Where(IsSpoken).Select(Text));

        /// <summary>A letter, a digit or a vowel sign: something heard, unlike punctuation.</summary>
        public static bool IsSpoken(int c) => IsSpoken(Text(c), 0);

        static bool IsSpoken(string s, int i)
        {
            switch (char.GetUnicodeCategory(s, i))
            {
                case UnicodeCategory.UppercaseLetter:
                case UnicodeCategory.LowercaseLetter:
                case UnicodeCategory.TitlecaseLetter:
                case UnicodeCategory.ModifierLetter:
                case UnicodeCategory.OtherLetter:
                case UnicodeCategory.DecimalDigitNumber:
                case UnicodeCategory.LetterNumber:
                case UnicodeCategory.OtherNumber:
                case UnicodeCategory.SpacingCombiningMark:
                    return true;
                case UnicodeCategory.NonSpacingMark:
                    return s[i] >= 0x5b0 && Silent.IndexOf(s[i]) < 0;
                default:
                    return false;
            }
        }

        /// <summary>Marks that are no letters of their own: nuktas, viramas and the like.</summary>
        const string Silent = "\u093c\u094d\u09bc\u09cd\u0a3c\u0a4d\u0abc\u0acd\u0b3c\u0b4d\u0bcd\u0c4d\u0cbc\u0ccd\u0d4d\u0dca\u0e47\u0e48\u0e49\u0e4a\u0e4b\u0e4c\u0e4e\u0ec8\u0ec9\u0eca\u0ecb\u0ecc\u1037\u1039\u103a\u17c9\u17ca\u17cb\u17cc\u17cd\u17ce\u17cf\u17d0\u17d1\u17d2\u17d3\u17dd";

        #endregion

        #region Scripts without spaces

        /// <summary>
        /// Words of a script written without spaces cut into parts with times of their own: characters, or Khmer syllables.
        /// All parts of a word but the first are joined to the one before.
        /// </summary>
        static List<Draft> Split(List<Draft> ws, Units units)
        {
            if (units == Units.Word) return ws;
            var r = new List<Draft>();
            foreach (var w in ws)
            {
                var c = CodePoints(w.Text).ToArray();
                bool cut = units == Units.Character ? c.Any(IsWide) : c.Any(IsKhmer);
                if (!cut)
                {
                    r.Add(w);
                    continue;
                }
                var at = new int[c.Length + 1];         // where each character begins in the text
                for (int i = 0; i < c.Length; i++) at[i + 1] = at[i] + (c[i] > 0xffff ? 2 : 1);
                bool first = true;
                foreach (var p in units == Units.Character ? Characters(c) : Syllables(c))
                {
                    double t = TimeAt(w, at[p.Key]), end = TimeAt(w, at[p.Value - 1]);
                    r.Add(new Draft
                    {
                        Text = w.Text.Substring(at[p.Key], at[p.Value] - at[p.Key]), First = t, Last = end, LastSpoken = end,
                        Tokens = new List<KeyValuePair<int, double>> { new KeyValuePair<int, double>(0, t) }, Joined = !first || w.Joined
                    });
                    first = false;
                }
            }
            return r;
        }

        static double TimeAt(Draft w, int at)
        {
            int i = w.Tokens.FindLastIndex(k => k.Key <= at);
            return i < 0 ? w.First : w.Tokens[i].Value;
        }

        static bool IsWide(int c) => c >= 0x2e80 && char.IsLetter(Text(c), 0);

        static bool OneOf(string s, int c) => c <= 0xffff && s.IndexOf((char)c) >= 0;

        /// <summary>
        /// A part per character; a run of other letters or digits is one part. Punctuation stays with the part before, an
        /// opening quote or bracket goes with the one after.
        /// </summary>
        static List<KeyValuePair<int, int>> Characters(int[] c)
        {
            Func<int, bool> run = x => IsSpoken(x) && !IsWide(x), opening = x => OneOf("«“「『《(（\"", x);
            var r = new List<KeyValuePair<int, int>>();
            int from = 0;
            for (int i = 1; i <= c.Length; i++)
            {
                if (i < c.Length && (opening(c[i - 1])
                    || !(IsWide(c[i]) || opening(c[i]) || (run(c[i]) && !(run(c[i - 1]) || OneOf(".,:'-%", c[i - 1])))))) continue;
                r.Add(new KeyValuePair<int, int>(from, i));
                from = i;
            }
            return r;
        }

        static bool IsKhmer(int c) => c >= 0x1780 && c <= 0x17ff;

        /// <summary>
        /// First clusters: a consonant or independent vowel with its subscripts and signs. Then, from the right, a bare
        /// consonant becomes the final one of the syllable before it, when that one has none yet.
        /// </summary>
        static List<KeyValuePair<int, int>> Syllables(int[] c)
        {
            Func<int, bool> latin = x => IsSpoken(x) && !IsKhmer(x) && (x < 0x80 || char.IsLetter(char.ConvertFromUtf32(x), 0));
            var r = new List<KeyValuePair<int, int>>();
            int from = 0;
            for (int i = 1; i <= c.Length; i++)
            {
                if (i < c.Length && (c[i - 1] == 0x17d2 || !((c[i] >= 0x1780 && c[i] <= 0x17b3)
                    || (latin(c[i]) ? !(latin(c[i - 1]) || OneOf(".,:'-", c[i - 1])) : OneOf("«(\"“", c[i]))))) continue;
                r.Add(new KeyValuePair<int, int>(from, i));
                from = i;
            }
            Func<KeyValuePair<int, int>, int, bool> has = (p, x) => Array.IndexOf(c, x, p.Key, p.Value - p.Key) >= 0;
            Func<KeyValuePair<int, int>, bool> bare = p =>
            {
                if (c[p.Key] < 0x1780 || c[p.Key] > 0x17a2) return false;
                for (int i = p.Key + 1; i < p.Value; i++)
                    if (!((c[i] >= 0x17c9 && c[i] <= 0x17d1) || c[i] == 0x17d3 || c[i] == 0x17dd)) return false;
                return true;
            };
            // a cluster with the bantoc is itself a final one: it takes none
            var final = r.Select(p => has(p, 0x17cb)).ToArray();
            var keep = r.Select(p => true).ToArray();
            for (int i = r.Count - 1; i > 0; i--)
            {
                // before a subscript, between two consonants without a vowel, a bare consonant starts a syllable of its own
                bool own = i + 1 < r.Count && keep[i + 1] && has(r[i + 1], 0x17d2) && bare(r[i - 1]) && !has(r[i], 0x17cb);
                int before = c[r[i - 1].Value - 1];
                if (!bare(r[i]) || own || final[i - 1] || !IsKhmer(before) || (before >= 0x17d4 && before <= 0x17dc)) continue;
                r[i - 1] = new KeyValuePair<int, int>(r[i - 1].Key, r[i].Value);
                final[i - 1] = true;
                keep[i] = false;
            }
            return r.Where((p, i) => keep[i]).ToList();
        }

        #endregion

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
                while (a < w.Length && !IsSpoken(w, a)) a++;
                w = w.Substring(0, a).Replace('»', '«') + w.Substring(a);
                while (b > 0 && !IsSpoken(w, b - 1)) b--;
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
