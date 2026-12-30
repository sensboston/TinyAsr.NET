using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;

namespace TinyAsr
{
    /// <summary>
    /// Splits long texts (over 300 characters) into paragraphs with the tinypar model. A break is a word of its own, "\n\n"
    /// or "\n". Read-only once loaded, so it can be shared by threads.
    /// </summary>
    public sealed class Paragraphs
    {
        const int Buckets = 8192, Emb = 64, LangEmb = 16, Scalars = 15, In = Emb * 3 + Scalars + LangEmb;
        const int Dim = 160, Heads = 4, HeadDim = Dim / Heads, Ffn = 320;
        const int MaxSentences = 64;                // the model sees at once
        const int MinText = 300;                    // characters before the first break
        const int MinSentences = 2, MinBlock = 180; // the shortest paragraph
        const int LongBlock = 8;                    // sentences after which a weaker sign is enough
        const float WeakSign = 0.22f;

        sealed class Norm
        {
            readonly float[] w, b;

            public Norm(Func<string, int, float[]> t, string name, int d)
            {
                w = t(name + ".weight", d);
                b = t(name + ".bias", d);
            }

            public float[] Apply(float[] x)
            {
                int d = w.Length;
                var o = new float[x.Length];
                for (int i = 0; i < x.Length; i += d)
                {
                    float mean = 0f, var = 0f;
                    for (int j = 0; j < d; j++) mean += x[i + j];
                    mean /= d;
                    for (int j = 0; j < d; j++) var += (x[i + j] - mean) * (x[i + j] - mean);
                    float s = 1f / (float)Math.Sqrt(var / d + 1e-5f);
                    for (int j = 0; j < d; j++) o[i + j] = (x[i + j] - mean) * s * w[j] + b[j];
                }
                return o;
            }
        }

        sealed class Layer
        {
            public Norm Norm1, Norm2;
            public Linear Qkv, Out, Ff1, Ff2;
        }

        readonly string[] languages;
        readonly float lineBreak, paragraphBreak;   // least probabilities
        readonly float[] embedding, languageEmbedding, positions;
        readonly Linear input, head1, head2;
        readonly Norm inputNorm, headNorm;
        readonly Layer[] layers = new Layer[4];

        #region Loading

        /// <summary>Loads from the content of tinypar.tpar, plain or gzipped.</summary>
        public Paragraphs(byte[] model)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            var b = Recognizer.Unpack(model);
            if (b.Length < 12 || Encoding.ASCII.GetString(b, 0, 5) != "TPAR4") throw new InvalidDataException("not a TPAR4 paragraph model");
            int length = BitConverter.ToInt32(b, 8), at = 12 + length;
            if (length < 0 || length > b.Length - 12) throw Bad("truncated");
            string header = Encoding.UTF8.GetString(b, 12, length);

            languages = Strings(Between(header, "\"lang_list\":", '[', ']'));
            if (languages.Length == 0) throw Bad("no languages");
            lineBreak = Threshold(header, "tau_nl", 0.45f);
            paragraphBreak = Math.Max(Threshold(header, "tau_pp", 0.34f), 0.5f);

            var tensors = new Dictionary<string, float[]>();
            int from = header.IndexOf("\"tensors\":", StringComparison.Ordinal);
            for (int p = from; p >= 0 && (p = header.IndexOf('{', p)) >= 0; p++)
            {
                int end = header.IndexOf('}', p);
                if (end < 0) throw Bad("header");
                string o = header.Substring(p, end - p);
                int n = 1;
                foreach (string d in Between(o, "\"shape\":", '[', ']').Split(',')) n = checked(n * Integer(d));
                tensors[Field(o, "name")] = Field(o, "dtype") == "q4g64" ? Nibbles(b, ref at, n, Integer(Field(o, "n_packed")), Integer(Field(o, "n_scales"))) : Halves(b, ref at, n);
            }
            Func<string, int, float[]> t = (name, n) =>
            {
                float[] v;
                if (!tensors.TryGetValue(name, out v) || v.Length != n) throw Bad(name);
                return v;
            };
            Func<string, int, int, Linear> linear = (name, n, k) =>
            {
                var l = Linear.FromRows(t(name + ".weight", n * k), n, k);
                l.Bias = t(name + ".bias", n);
                return l;
            };
            embedding = t("emb.weight", Buckets * Emb);
            languageEmbedding = t("lang_emb.weight", languages.Length * LangEmb);
            positions = t("pos_emb.weight", MaxSentences * Dim);
            input = linear("in_proj.0", Dim, In);
            inputNorm = new Norm(t, "in_proj.1", Dim);
            for (int i = 0; i < layers.Length; i++)
            {
                string p = "encoder.layers." + i + ".";
                var qkv = Linear.FromRows(t(p + "self_attn.in_proj_weight", 3 * Dim * Dim), 3 * Dim, Dim);
                qkv.Bias = t(p + "self_attn.in_proj_bias", 3 * Dim);
                layers[i] = new Layer
                {
                    Norm1 = new Norm(t, p + "norm1", Dim), Norm2 = new Norm(t, p + "norm2", Dim), Qkv = qkv,
                    Out = linear(p + "self_attn.out_proj", Dim, Dim), Ff1 = linear(p + "linear1", Ffn, Dim), Ff2 = linear(p + "linear2", Dim, Ffn)
                };
            }
            headNorm = new Norm(t, "head.0", 2 * Dim);
            head1 = linear("head.1", Dim, 2 * Dim);
            head2 = linear("head.3", 3, Dim);
        }

        /// <summary>Loads from a file, plain or gzipped.</summary>
        public static Paragraphs Load(string path) => new Paragraphs(File.ReadAllBytes(path));

        static InvalidDataException Bad(string what) => new InvalidDataException("paragraph model: " + what);

        static string Between(string s, string key, char open, char close)
        {
            int p = s.IndexOf(key, StringComparison.Ordinal);
            int a = p < 0 ? -1 : s.IndexOf(open, p), b = a < 0 ? -1 : s.IndexOf(close, a);
            if (b < 0) throw Bad("header");
            return s.Substring(a + 1, b - a - 1);
        }

        static string[] Strings(string s) => s.Split(',').Select(v => v.Trim().Trim('"')).Where(v => v.Length > 0).ToArray();

        /// <summary>The value of a key in a flat JSON object.</summary>
        static string Field(string o, string key)
        {
            int p = o.IndexOf("\"" + key + "\":", StringComparison.Ordinal);
            if (p < 0) throw Bad("header");
            string v = o.Substring(p + key.Length + 3).TrimStart();
            return v.Length > 0 && v[0] == '"' ? v.Substring(1, Math.Max(v.IndexOf('"', 1), 1) - 1) : new string(v.TakeWhile(c => char.IsDigit(c) || "+-.eE".IndexOf(c) >= 0).ToArray());
        }

        static int Integer(string s)
        {
            int v;
            if (!int.TryParse(s.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out v)) throw Bad("header");
            return v;
        }

        static float Threshold(string header, string key, float standard)
        {
            float v;
            if (header.IndexOf("\"" + key + "\":", StringComparison.Ordinal) < 0) return standard;
            if (!float.TryParse(Field(header, key), NumberStyles.Float, CultureInfo.InvariantCulture, out v)) throw Bad("header");
            return Math.Min(Math.Max(v, 0.05f), 0.95f);
        }

        static float[] Halves(byte[] b, ref int at, int n)
        {
            if (n > (b.Length - at) / 2) throw Bad("truncated");
            var v = new float[n];
            for (int i = 0; i < n; i++, at += 2) v[i] = ModelFile.Half(BitConverter.ToUInt16(b, at));
            return v;
        }

        static float[] Nibbles(byte[] b, ref int at, int n, int packed, int scales)
        {
            if (packed < (n + 1) / 2 || scales / 2 < (n + 63) / 64 || packed > b.Length - at || scales > b.Length - at - packed) throw Bad("truncated");
            var v = new float[n];
            for (int i = 0; i < n; i++)
                v[i] = (((b[at + i / 2] >> (4 * (i & 1))) & 15) - 8) * ModelFile.Half(BitConverter.ToUInt16(b, at + packed + i / 64 * 2));
            at += packed + scales;
            return v;
        }

        #endregion

        #region Model

        static float Gelu(float x) => 0.5f * x * (1f + MathF32.Tanh(0.7978846f * (x + 0.044715f * x * x * x)));

        static bool IsCjk(int c) => (c >= 0x3040 && c <= 0x30ff) || (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x4e00 && c <= 0x9fff) || (c >= 0xac00 && c <= 0xd7af);

        static bool AnyCjk(IEnumerable<string> chars) => chars.Any(c => IsCjk(c[0]));

        /// <summary>The mean of the embeddings of the text's character trigrams (pairs in Chinese, Japanese and Korean).</summary>
        void Embed(string s, float[] o, int at)
        {
            var c = Words.Characters(" " + s.Trim().ToLowerInvariant() + " ");
            int n = AnyCjk(c) ? 2 : 3, count = Math.Max(1, c.Length - n + 1);
            for (int i = 0; i < count; i++)
            {
                uint h = 2166136261;
                foreach (byte b in Encoding.UTF8.GetBytes(string.Concat(c.Skip(i).Take(n)))) h = unchecked((h ^ b) * 16777619);
                MathF32.Add(o, at, embedding, (int)(h % Buckets) * Emb, Emb);
            }
            for (int i = 0; i < Emb; i++) o[at + i] /= count;
        }

        static HashSet<string> Grams(string s)
        {
            string lower = s.Trim().ToLowerInvariant();
            var c = Words.Characters(lower).Take(220).ToArray();
            int n = AnyCjk(c) ? 2 : 4;
            var r = new HashSet<string>(StringComparer.Ordinal);
            if (c.Length < n && lower.Length > 0) r.Add(lower);
            for (int i = 0; i + n <= c.Length; i++) r.Add(string.Concat(c.Skip(i).Take(n)));
            return r;
        }

        static HashSet<string> LongWords(string s)
        {
            var r = new HashSet<string>(StringComparer.Ordinal);
            var word = new List<string>();
            foreach (string c in Words.Characters(s.ToLowerInvariant() + " "))
            {
                if (c == "_" || Words.IsSpoken(char.ConvertToUtf32(c, 0)))
                {
                    word.Add(c);
                    continue;
                }
                if (word.Count >= 3) r.Add(string.Concat(word));
                word.Clear();
            }
            return r;
        }

        static float Overlap(ICollection<string> a, HashSet<string> b)
        {
            if (a.Count == 0 || b.Count == 0) return 0f;
            int both = a.Count(b.Contains);
            return both / (float)(a.Count + b.Count - both);
        }

        float[] Features(IList<string> sentences, int language)
        {
            int n = sentences.Count;
            var x = new float[n * In];
            HashSet<string>[] grams = sentences.Select(Grams).ToArray(), words = sentences.Select(LongWords).ToArray();
            Func<int, int, float> before = (i, k) =>        // likeness to the k sentences before
            {
                var u = new HashSet<string>(StringComparer.Ordinal);
                for (int j = Math.Max(0, i - k); j < i; j++) u.UnionWith(grams[j]);
                return Overlap(u, grams[i]);
            };
            for (int i = 0; i < n; i++)
            {
                string s = sentences[i];
                var c = Words.Characters(s);
                int at = i * In;
                Embed(string.Concat(c.Take(24)), x, at);
                Embed(string.Concat(c.Take(220)), x, at + Emb);
                Embed(string.Concat(c.Skip(c.Length - 20)), x, at + 2 * Emb);
                at += 3 * Emb;
                char last = s.Length > 0 ? s[s.Length - 1] : ' ', first = s.Length > 0 ? s[0] : ' ';
                x[at] = (float)Math.Log(1 + c.Length) / 5f;
                x[at + 1] = (float)Math.Log(1 + s.Split((char[])null, StringSplitOptions.RemoveEmptyEntries).Length) / 4f;
                x[at + 2] = "?؟？".IndexOf(last) >= 0 ? 1f : 0f;
                x[at + 3] = "!！".IndexOf(last) >= 0 ? 1f : 0f;
                x[at + 4] = last == ':' ? 1f : 0f;
                x[at + 5] = last == '…' || s.EndsWith("...", StringComparison.Ordinal) ? 1f : 0f;
                x[at + 6] = s.Any(d => d >= '0' && d <= '9') ? 1f : 0f;
                x[at + 7] = "\"'«“—-".IndexOf(first) >= 0 ? 1f : 0f;
                x[at + 8] = before(i, 1);
                x[at + 9] = before(i, 2);
                x[at + 10] = before(i, 3);
                x[at + 11] = i + 1 < n ? Overlap(grams[i], grams[i + 1]) : 0f;
                x[at + 12] = i > 0 ? Overlap(words[i - 1], words[i]) : 0f;
                // the last two scalars are the pause before the sentence and whether it is known: unused, as in the original
                Array.Copy(languageEmbedding, language * LangEmb, x, at + Scalars, LangEmb);
            }
            return x;
        }

        /// <summary>For each sentence the probabilities of a space, a line break and a paragraph break before it.</summary>
        internal float[][] Predict(IList<string> sentences, string language)
        {
            int n = sentences.Count;
            string code = language.Split('-', '_')[0];
            int lang = Math.Max(0, Array.FindIndex(languages, l => string.Equals(l, code, StringComparison.OrdinalIgnoreCase)));
            var x = inputNorm.Apply(input.Apply(Features(sentences, lang), 0, n));
            for (int i = 0; i < x.Length; i++) x[i] = Gelu(x[i]) + positions[Math.Min(i / Dim, MaxSentences - 1) * Dim + i % Dim];

            foreach (var l in layers)
            {
                var qkv = l.Qkv.Apply(l.Norm1.Apply(x), 0, n);
                var sum = new float[n * Dim];
                for (int h = 0; h < Heads; h++)
                    for (int i = 0; i < n; i++)
                    {
                        var w = new float[n];
                        for (int j = 0; j < n; j++)
                        {
                            float dot = 0f;
                            for (int d = 0; d < HeadDim; d++) dot += qkv[i * 3 * Dim + h * HeadDim + d] * qkv[(j * 3 + 1) * Dim + h * HeadDim + d];
                            w[j] = dot / (float)Math.Sqrt(HeadDim);
                        }
                        Softmax(w);
                        for (int j = 0; j < n; j++)
                            for (int d = 0; d < HeadDim; d++) sum[i * Dim + h * HeadDim + d] += w[j] * qkv[(j * 3 + 2) * Dim + h * HeadDim + d];
                    }
                MathF32.Add(x, 0, l.Out.Apply(sum, 0, n), 0, x.Length);
                var f = l.Ff1.Apply(l.Norm2.Apply(x), 0, n);
                for (int i = 0; i < f.Length; i++) f[i] = Gelu(f[i]);
                MathF32.Add(x, 0, l.Ff2.Apply(f, 0, n), 0, x.Length);
            }

            var pairs = new float[n * 2 * Dim];
            for (int i = 0; i < n; i++)
            {
                Array.Copy(x, Math.Max(0, i - 1) * Dim, pairs, i * 2 * Dim, Dim);
                Array.Copy(x, i * Dim, pairs, (i * 2 + 1) * Dim, Dim);
            }
            var y = head1.Apply(headNorm.Apply(pairs), 0, n);
            for (int i = 0; i < y.Length; i++) y[i] = Gelu(y[i]);
            y = head2.Apply(y, 0, n);
            var r = new float[n][];
            for (int i = 0; i < n; i++) Softmax(r[i] = new[] { y[i * 3], y[i * 3 + 1], y[i * 3 + 2] });
            return r;
        }

        static unsafe void Softmax(float[] v)
        {
            fixed (float* p = v) MathF32.Softmax(p, v.Length);
        }

        #endregion

        #region Sentences

        static bool IsBreak(Word w) => w.Text == "\n" || w.Text == "\n\n";

        static bool EndsSentence(string s)
        {
            s = s.TrimEnd('"', '\'', '»', '”', ')', ']');
            return s.Length > 0 && !s.EndsWith("...", StringComparison.Ordinal) && ".!?。？！؟।॥។៕။።։۔།".IndexOf(s[s.Length - 1]) >= 0;
        }

        static bool StartsLower(string s)
        {
            foreach (char c in s) if (char.IsLetter(c)) return char.IsLower(c);
            return false;
        }

        /// <summary>Sentences; none begins with a small letter, as after an abbreviation.</summary>
        static List<List<Word>> Sentences(IEnumerable<Word> words)
        {
            var ws = words.Where(w => !IsBreak(w)).ToList();
            var r = new List<List<Word>>();
            var cur = new List<Word>();
            for (int i = 0; i < ws.Count; i++)
            {
                cur.Add(ws[i]);
                if (i + 1 < ws.Count && (!EndsSentence(ws[i].Text) || StartsLower(ws[i + 1].Text))) continue;
                r.Add(cur);
                cur = new List<Word>();
            }
            return r;
        }

        internal static List<string> Texts(IEnumerable<Word> words) => Sentences(words).Select(Word.Join).ToList();

        static int Length(string s) => Words.CodePoints(s).Count();

        static void Break(List<Word> o, List<Word> sentence, bool paragraph)
        {
            var w = sentence[0];
            o.Add(new Word(paragraph ? "\n\n" : "\n", w.Start, w.Start, true));
            o.Add(new Word(w.Text, w.Start, w.End, true));
            o.AddRange(sentence.Skip(1));
        }

        #endregion

        /// <summary>The words of a whole text with line breaks among them.</summary>
        /// <param name="words">The words of a recognition, such as all those a <see cref="LiveTranscription"/> gave.</param>
        /// <param name="language">Code of their language.</param>
        public IReadOnlyList<Word> Split(IEnumerable<Word> words, string language)
        {
            if (words == null) throw new ArgumentNullException(nameof(words));
            var parts = Sentences(words);
            var texts = parts.Select(Word.Join).ToList();
            var lengths = texts.Select(Length).ToArray();
            int n = parts.Count;
            if (n < 2 || lengths.Sum() < MinText) return parts.SelectMany(p => p).ToList();

            var p3 = new float[n][];
            p3[0] = new[] { 1f, 0f, 0f };
            for (int start = 0; ; start += 56)          // windows of 60 sentences, overlapping by 4
            {
                int m = Math.Min(60, n - start);
                var p = Predict(texts.GetRange(start, m), language ?? "");
                for (int k = start == 0 ? 1 : 4; k < m; k++) p3[start + k] = p[k];
                if (start + m >= n) break;
            }

            var breaks = new int[n];                    // 1: a line, 2: a paragraph
            for (int i = 1, last = 0; i < n; i++)
            {
                if (p3[i][1] >= lineBreak && p3[i][1] >= p3[i][2]) breaks[i] = 1;
                else if (p3[i][2] >= paragraphBreak && i - last >= MinSentences && lengths.Skip(last).Take(i - last).Sum() >= MinBlock) breaks[i] = 2;
                if (breaks[i] != 0) last = i;
            }
            // a long paragraph is split where a break is the likeliest
            for (int i = 1, last = 0; i < n; i++)
            {
                if (breaks[i] != 0) last = i;
                else if (i - last >= LongBlock)
                {
                    int best = last + 3;
                    for (int j = best + 1; j <= i; j++) if (p3[j][2] > p3[best][2]) best = j;
                    if (p3[best][2] < WeakSign) continue;
                    breaks[best] = 2;
                    i = last = best;
                }
            }
            var o = new List<Word>();
            for (int i = 0; i < n; i++)
                if (breaks[i] == 0) o.AddRange(parts[i]);
                else Break(o, parts[i], breaks[i] == 2);
            return o;
        }

        /// <summary>Finds the breaks of a text whose words come piece by piece.</summary>
        internal sealed class Running
        {
            readonly Paragraphs model;
            readonly List<string> history = new List<string>();
            int sentences, length, total;               // of the current paragraph; characters in all
            bool ended = true;                          // the piece before ended with a sentence

            public Running(Paragraphs model) { this.model = model; }

            /// <summary>A sentence going on from the one before never starts a paragraph.</summary>
            static bool GoesOn(bool ended, string text) => !ended || StartsLower(text);

            /// <summary>Whether Add would look at the pieces after this one.</summary>
            public bool LooksAhead(IEnumerable<Word> piece)
            {
                bool first = history.Count == 0, end = ended;
                int n = total;
                foreach (var s in Sentences(piece))
                {
                    string text = Word.Join(s);
                    n += Length(text);
                    bool on = !first && GoesOn(end, text);
                    first = false;
                    end = EndsSentence(s[s.Count - 1].Text);
                    if (!on && n >= MinText) return true;
                }
                return false;
            }

            /// <summary>The words of a piece with its breaks. ahead: the sentences after it that are known already.</summary>
            public List<Word> Add(IEnumerable<Word> piece, IEnumerable<string> ahead, string language)
            {
                var o = new List<Word>();
                var parts = Sentences(piece);
                var texts = parts.Select(Word.Join).ToList();
                for (int i = 0; i < parts.Count; i++)
                {
                    var s = parts[i];
                    int n = Length(texts[i]);
                    bool first = history.Count == 0, on = !first && GoesOn(ended, texts[i]);
                    total += n;
                    ended = EndsSentence(s[s.Count - 1].Text);
                    int kind = 0;
                    if (on) history[history.Count - 1] += (s[0].Joined ? "" : " ") + texts[i];
                    else
                    {
                        while (history.Count >= 44) history.RemoveAt(0);
                        history.Add(texts[i]);
                        if (!first && total >= MinText)
                        {
                            var p = model.Predict(history.Concat(texts.Skip(i + 1)).Concat(ahead).Take(MaxSentences).ToList(), language)[history.Count - 1];
                            if (p[1] >= model.lineBreak && p[1] >= p[2]) kind = 1;
                            else if (p[2] >= model.paragraphBreak && sentences >= MinSentences && length >= MinBlock) kind = 2;
                            else if (p[2] >= WeakSign && sentences >= LongBlock) kind = 2;
                        }
                        sentences = kind == 0 ? sentences + 1 : 1;
                    }
                    length = kind == 0 ? length + n : n;
                    if (kind == 0) o.AddRange(s);
                    else Break(o, s, kind == 2);
                }
                return o;
            }
        }
    }
}
