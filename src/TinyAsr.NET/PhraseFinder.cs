using System;
using System.Collections.Generic;
using System.Linq;

namespace TinyAsr
{
    /// <summary>
    /// Picks the words of a text worth handing to the beam search as phrases. A word that is one piece of the vocabulary is
    /// common and known to the model; the more pieces a word takes, the rarer it is.
    /// </summary>
    internal static class PhraseFinder
    {
        const float Title = 1.8f;       // texts of this weight are names: pairs of words count too

        public static List<string> Find(string[] pieces, int[] allowed, IEnumerable<KeyValuePair<string, float>> texts, int most)
        {
            var found = new Dictionary<string, KeyValuePair<string, float>>();     // by lower case: as written, score
            var order = new List<string>();
            Action<string, string, float> add = (key, shown, score) =>
            {
                KeyValuePair<string, float> old;
                if (!found.TryGetValue(key, out old)) order.Add(key);
                else if (score <= old.Value) return;
                found[key] = new KeyValuePair<string, float>(shown, score);
            };
            var known = new Dictionary<string, List<int>>();
            foreach (var t in texts)
            {
                if (t.Value <= 0f) continue;
                bool title = t.Value >= Title, sentenceStart = true;
                string before = null;
                int beforePieces = 0;
                foreach (string raw in t.Key.Split((char[])null, StringSplitOptions.RemoveEmptyEntries))
                {
                    string w = Clean(raw), lower = w.ToLowerInvariant(), previous = before;
                    int length = Words.CodePoints(w).Count();
                    bool mid = !sentenceStart;
                    sentenceStart = ".!?…".IndexOf(raw[raw.Length - 1]) >= 0;
                    before = null;
                    if (length < 3 || length > 32 || !Pronounceable(w)) continue;
                    List<int> ids;
                    if (!known.TryGetValue(lower, out ids)) known[lower] = ids = PhraseGraph.Encode(pieces, allowed, lower);
                    if (ids == null) continue;

                    bool name, camel, acronym;
                    Look(w, mid, out name, out camel, out acronym);
                    int n = ids.Count;
                    if (n <= 1 ? title && (camel || acronym) : n <= 8)
                    {
                        float rank = ids.Sum(i => (float)i) / (n * (float)pieces.Length);
                        add(lower, w, t.Value * (n + rank + ((camel ? 1.5f : 0f) + (name ? 1f : 0f) + (acronym ? 1.2f : 0f))));
                    }
                    if (!title || n > 6) continue;
                    if (previous != null && beforePieces + n >= 3 && beforePieces + n <= 9)
                    {
                        string pair = previous + " " + w;
                        add(pair.ToLowerInvariant(), pair, t.Value * (beforePieces + n + 1.5f));
                    }
                    before = w;
                    beforePieces = n;
                }
            }
            return order.Select(k => found[k]).OrderByDescending(f => f.Value).Take(most).Select(f => f.Key).ToList();
        }

        static string Clean(string s)
        {
            s = s.TrimStart("@#([{\"'«“—–-".ToCharArray());
            var c = Words.Characters(s);
            int n = c.Length;
            while (n > 0 && !Words.IsSpoken(char.ConvertToUtf32(c[n - 1], 0))) n--;
            return string.Concat(c.Take(n));
        }

        static bool Pronounceable(string s)
        {
            int letters = 0, digits = 0;
            foreach (string c in Words.Characters(s))
                if (char.IsNumber(c, 0)) digits++;
                else if (Words.IsSpoken(char.ConvertToUtf32(c, 0))) letters++;
                else if ("-'’".IndexOf(c[0]) < 0) return false;
            return letters >= 2 && digits <= 2;
        }

        /// <summary>name: a capital inside a sentence; camel: a capital inside the word; acronym: capitals only.</summary>
        static void Look(string s, bool midSentence, out bool name, out bool camel, out bool acronym)
        {
            bool upper = char.IsUpper(s, 0), lower = char.IsLower(s, 0), inside = false, all = upper;
            int letters = char.IsLetter(s, 0) ? 1 : 0;
            for (int i = 1; i < s.Length; i++)
            {
                if (!char.IsLetter(s[i])) continue;
                letters++;
                if (char.IsUpper(s[i])) inside |= lower;
                else
                {
                    all = false;
                    lower |= char.IsLower(s[i]);
                }
            }
            acronym = all && letters >= 3 && letters <= 6;
            camel = inside || (upper && lower && s.Skip(1).Any(char.IsUpper));
            name = midSentence && upper && lower;
        }
    }
}
