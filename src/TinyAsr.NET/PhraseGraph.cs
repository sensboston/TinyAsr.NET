using System;
using System.Collections.Generic;
using System.Globalization;

namespace TinyAsr
{
    /// <summary>
    /// Phrases the beam search is biased toward: an Aho-Corasick automaton over vocabulary ids. Every token along a
    /// phrase earns a bonus, taken back if the phrase is not completed.
    /// </summary>
    internal sealed class PhraseGraph
    {
        sealed class Node
        {
            public readonly Dictionary<int, int> Next = new Dictionary<int, int>();
            public int Fail;
            public float Pending, Output;
            public bool End;
        }

        public const int MaxPhrases = 64;
        const int MaxTokens = 12;
        readonly List<Node> nodes = new List<Node> { new Node() };

        /// <summary>null if no phrase can be written with at least two of the allowed vocabulary ids.</summary>
        public static PhraseGraph Build(string[] pieces, int[] allowed, IEnumerable<string> phrases, float score)
        {
            var g = new PhraseGraph();
            int count = 0;
            foreach (string raw in phrases)
            {
                string s = (raw ?? "").Trim();
                if (s.Length == 0) continue;
                if (++count > MaxPhrases) break;
                string lower = s.ToLowerInvariant();
                foreach (string v in new HashSet<string> { s, lower, CultureInfo.InvariantCulture.TextInfo.ToTitleCase(lower) })
                {
                    var ids = Encode(pieces, allowed, v);
                    if (ids != null && ids.Count >= 2 && ids.Count <= MaxTokens) g.Insert(ids);
                }
            }
            if (g.nodes.Count == 1) return null;
            g.Link(score);
            return g;
        }

        void Insert(List<int> ids)
        {
            int cur = 0;
            foreach (int id in ids)
            {
                int next;
                if (!nodes[cur].Next.TryGetValue(id, out next))
                {
                    next = nodes.Count;
                    nodes[cur].Next[id] = next;
                    nodes.Add(new Node());
                }
                cur = next;
            }
            nodes[cur].End = true;
        }

        void Link(float score)
        {
            var queue = new Queue<int>();
            queue.Enqueue(0);
            while (queue.Count > 0)
            {
                int u = queue.Dequeue();
                foreach (var e in nodes[u].Next)
                {
                    var c = nodes[e.Value];
                    float bonus = nodes[u].Pending + score;
                    if (c.End) c.Output = bonus;
                    else c.Pending = bonus;
                    if (u != 0) c.Fail = Follow(nodes[u].Fail, e.Key);
                    queue.Enqueue(e.Value);
                }
            }
        }

        int Follow(int state, int id)
        {
            for (; ; state = nodes[state].Fail)
            {
                int next;
                if (nodes[state].Next.TryGetValue(id, out next)) return next;
                if (state == 0) return 0;
            }
        }

        /// <summary>The state after a token, and the change of the hypothesis' score.</summary>
        public int Step(int state, int id, out float delta)
        {
            int next = Follow(state, id);
            delta = nodes[next].Pending + nodes[next].Output - nodes[state].Pending;
            return next;
        }

        /// <summary>The bonus to take back when the audio ends inside a phrase.</summary>
        public float Unfinished(int state) => nodes[state].Pending;

        /// <summary>The fewest pieces that spell the phrase; among equals the most frequent ones (lowest ids).</summary>
        public static List<int> Encode(string[] pieces, int[] allowed, string phrase)
        {
            var all = new List<int>();
            foreach (string word in phrase.Split((char[])null, StringSplitOptions.RemoveEmptyEntries))
            {
                string s = "\u2581" + word;
                int n = s.Length;
                var count = new int[n + 1];
                var sum = new long[n + 1];
                var piece = new int[n + 1];
                for (int i = 1; i <= n; i++) count[i] = int.MaxValue;
                for (int at = 0; at < n; at++)
                {
                    if (count[at] == int.MaxValue) continue;
                    foreach (int id in allowed)
                    {
                        string p = pieces[id];
                        if (id == 0 || id == Words.EndOfTurn || p.Length == 0 || p[0] == '<' || string.CompareOrdinal(s, at, p, 0, p.Length) != 0) continue;
                        int to = at + p.Length;
                        if (count[at] + 1 > count[to] || (count[at] + 1 == count[to] && sum[at] + id >= sum[to])) continue;
                        count[to] = count[at] + 1;
                        sum[to] = sum[at] + id;
                        piece[to] = id;
                    }
                }
                if (count[n] == int.MaxValue) return null;
                var ids = new List<int>();
                for (int at = n; at > 0; at -= pieces[piece[at]].Length) ids.Add(piece[at]);
                ids.Reverse();
                all.AddRange(ids);
            }
            return all;
        }
    }
}
