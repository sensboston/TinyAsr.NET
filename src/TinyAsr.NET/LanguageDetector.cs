using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;

namespace TinyAsr
{
    /// <summary>A language and how likely it is spoken.</summary>
    public sealed class DetectedLanguage
    {
        internal DetectedLanguage(string code, float probability)
        {
            Code = code;
            Probability = probability;
        }

        /// <summary>Code of the language.</summary>
        public string Code { get; }
        /// <summary>Probability among the languages asked for, 0..1.</summary>
        public float Probability { get; }

        /// <inheritdoc/>
        public override string ToString() => Code;
    }

    /// <summary>
    /// Finds out which language is spoken with the tinylid model: the encoder of Whisper tiny and a classifier. Read-only once
    /// loaded, so it can be shared by threads.
    /// </summary>
    public sealed unsafe class LanguageDetector
    {
        const int Fft = 400, Hop = 160, Bins = Fft / 2 + 1, Longest = 30 * Recognizer.SampleRate;

        sealed class Norm
        {
            public float[] Weight, Bias;

            public void Apply(float[] x)
            {
                int d = Weight.Length;
                for (int i = 0; i + d <= x.Length; i += d)
                {
                    float mean = 0f, var = 0f;
                    for (int j = 0; j < d; j++) mean += x[i + j];
                    mean /= d;
                    for (int j = 0; j < d; j++) var += (x[i + j] - mean) * (x[i + j] - mean);
                    float s = 1f / (float)Math.Sqrt(var / d + 1e-5f);
                    for (int j = 0; j < d; j++) x[i + j] = (x[i + j] - mean) * s * Weight[j] + Bias[j];
                }
            }
        }

        sealed class Layer
        {
            public Norm Norm1, Norm2;
            public Linear Qkv, Out, Ff1, Ff2;
        }

        readonly Vad vad;
        readonly int mels, dim, heads;
        readonly string[] codes;
        readonly int[][] close;                 // the languages close to each one
        readonly Linear melFilters, conv1, conv2, head;
        readonly Layer[] layers;
        readonly Norm outNorm, poolNorm;
        readonly float[] pool, positions;
        readonly float poolBias;

        #region Loading

        /// <summary>Loads from the content of tinylid.bin and of silero_vad.onnx, plain or gzipped.</summary>
        /// <param name="model">The tinylid.bin file.</param>
        /// <param name="vad">The silero_vad.onnx file: only speech is listened to.</param>
        /// <param name="exact">Compute in floats throughout; see <see cref="Recognizer"/>.</param>
        public LanguageDetector(byte[] model, byte[] vad, bool exact = false)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (vad == null) throw new ArgumentNullException(nameof(vad));
            Threads = Math.Max(1, Math.Min(4, Environment.ProcessorCount / 2));
            this.vad = new Vad(Recognizer.Unpack(vad));
            try
            {
                using (var r = new BinaryReader(new MemoryStream(Recognizer.Unpack(model))))
                {
                    if (Encoding.ASCII.GetString(r.ReadBytes(4)) != "TLID" || r.ReadInt32() != 1) throw new InvalidDataException("not a tinylid v1 model");
                    mels = Size(r, 1024);
                    dim = Size(r, 8192);
                    heads = Size(r, 64);
                    layers = new Layer[Size(r, 64)];
                    int n = Size(r, 4096);
                    if (dim % heads != 0 || dim % 2 != 0) throw Bad();
                    var wide = layers.Select(l => Size(r, 65536)).ToArray();

                    // a code may be followed by its close languages: "uk\0ru,be"
                    var names = Enumerable.Range(0, n).Select(i => Encoding.UTF8.GetString(r.ReadBytes(r.ReadByte())).Split('\0')).ToArray();
                    codes = names.Select(c => Renamed(c[0])).ToArray();
                    close = names.Select((c, i) => c.Skip(1).SelectMany(s => s.Split(',')).Select(s => IndexOf(Renamed(s))).Where(j => j >= 0 && j != i).ToArray()).ToArray();
                    if (close.All(c => c.Length == 0)) close = codes.Select(Neighbours).ToArray();

                    melFilters = Linear.FromRows(Floats(r, mels * Bins), mels, Bins);
                    conv1 = Read(r, dim, mels * 3, !exact);
                    conv2 = Read(r, dim, dim * 3, !exact);
                    float scale = 1f / (float)Math.Sqrt(dim / heads);
                    for (int i = 0; i < layers.Length; i++)
                    {
                        var l = layers[i] = new Layer { Norm1 = ReadNorm(r) };
                        var q = new Tensor(r, dim, dim);
                        var qb = Vector(r, dim);
                        Tensor k = new Tensor(r, dim, dim), v = new Tensor(r, dim, dim);
                        var bias = new float[3 * dim];
                        for (int j = 0; j < dim; j++) bias[j] = qb[j] * scale;
                        Vector(r, dim).CopyTo(bias, 2 * dim);
                        q.Scale(scale);
                        l.Qkv = Stack(!exact, q, k, v);
                        l.Qkv.Bias = bias;
                        l.Out = Read(r, dim, dim, !exact);
                        l.Norm2 = ReadNorm(r);
                        l.Ff1 = Read(r, wide[i], dim, !exact);
                        l.Ff2 = Read(r, dim, wide[i], !exact);
                    }
                    outNorm = ReadNorm(r);
                    pool = new Tensor(r, 1, dim).ToFloats();
                    poolBias = Vector(r, 1)[0];
                    poolNorm = ReadNorm(r);
                    head = Read(r, n, dim, !exact);
                }
            }
            catch (EndOfStreamException) { throw Bad(); }

            // sines, then cosines
            int half = dim / 2;
            positions = new float[Longest / Hop / 2 * dim];
            for (int t = 0; t < positions.Length / dim; t++)
                for (int i = 0; i < half; i++)
                {
                    double a = t * Math.Exp(-Math.Log(10000) / (half - 1) * i);
                    positions[t * dim + i] = (float)Math.Sin(a);
                    positions[t * dim + half + i] = (float)Math.Cos(a);
                }
        }

        /// <summary>Loads from files, plain or gzipped.</summary>
        public static LanguageDetector Load(string modelPath, string vadPath, bool exact = false)
        {
            return new LanguageDetector(File.ReadAllBytes(modelPath), File.ReadAllBytes(vadPath), exact);
        }

        static InvalidDataException Bad() => new InvalidDataException("language detection model: damaged");

        static int Size(BinaryReader r, int most)
        {
            int v = r.ReadInt32();
            if (v < 1 || v > most) throw Bad();
            return v;
        }

        static float[] Floats(BinaryReader r, int n)
        {
            var b = r.ReadBytes(checked(n * 4));
            if (b.Length < n * 4) throw new EndOfStreamException();
            var v = new float[n];
            Buffer.BlockCopy(b, 0, v, 0, b.Length);
            return v;
        }

        /// <summary>A matrix of the file: floats, or 4-bit codes with a scale per group of weights.</summary>
        sealed class Tensor
        {
            public readonly int Rows, Columns, Group;       // Group 0: floats
            readonly float[] values, scales;
            readonly byte[] packed;

            public Tensor(BinaryReader r, int rows, int columns)
            {
                Rows = rows;
                Columns = columns;
                int kind = r.ReadByte(), n = checked(rows * columns);
                if (kind > 1 || r.ReadInt32() != rows || r.ReadInt32() != columns) throw Bad();
                if (kind == 0)
                {
                    values = Floats(r, n);
                    return;
                }
                Group = Size(r, n);
                if (n % Group != 0 || n % 2 != 0) throw Bad();
                scales = Enumerable.Range(0, n / Group).Select(i => ModelFile.Half(r.ReadUInt16())).ToArray();
                packed = r.ReadBytes(n / 2);
                if (packed.Length < n / 2) throw new EndOfStreamException();
            }

            /// <summary>Whether it can be multiplied without widening the codes.</summary>
            public bool Coded => Group >= 16 && Group % 16 == 0 && Columns % Group == 0;

            public sbyte Code(int row, int column)
            {
                int i = row * Columns + column;
                return (sbyte)(((packed[i / 2] >> (4 * (i & 1))) & 15) - 8);
            }

            public float ScaleOf(int row, int group) => scales[row * (Columns / Group) + group];

            public void Scale(float s)
            {
                var v = scales ?? values;
                for (int i = 0; i < v.Length; i++) v[i] *= s;
            }

            public float[] ToFloats() => values ?? Enumerable.Range(0, Rows * Columns).Select(i => Code(i / Columns, i % Columns) * scales[i / Group]).ToArray();
        }

        /// <summary>Matrices of one shape on top of each other.</summary>
        static Linear Stack(bool integer, params Tensor[] t)
        {
            int rows = t[0].Rows, k = t[0].Columns, group = t[0].Group;
            if (t.All(m => m.Coded && m.Group == group))
                return Linear.FromCodes(rows * t.Length, k, group, true, integer, (j, p) => t[j / rows].Code(j % rows, p), (j, c) => t[j / rows].ScaleOf(j % rows, c));
            return Linear.FromRows(t.SelectMany(m => m.ToFloats()).ToArray(), rows * t.Length, k);
        }

        static float[] Vector(BinaryReader r, int n) => new Tensor(r, n, 1).ToFloats();

        static Linear Read(BinaryReader r, int rows, int columns, bool integer)
        {
            var l = Stack(integer, new Tensor(r, rows, columns));
            l.Bias = Vector(r, rows);
            return l;
        }

        Norm ReadNorm(BinaryReader r) => new Norm { Weight = Vector(r, dim), Bias = Vector(r, dim) };

        #endregion

        #region Languages

        const string Other = "other";

        /// <summary>Codes of the languages it can tell, in no particular order.</summary>
        public IReadOnlyList<string> Languages => codes.Where(c => c != Other && c != "nospeech").ToArray();

        static string Renamed(string code) => code == "ckb" ? "ku-Sorani" : code == "kmr" ? "ku-Kurmanji" : code;

        static bool Same(string a, string b) => string.Equals(a, b, StringComparison.OrdinalIgnoreCase);

        static string Base(string code) => code.Split('-', '_')[0];

        int IndexOf(string code) => Array.FindIndex(codes, c => Same(c, code));

        /// <summary>The close languages when the file names none.</summary>
        int[] Neighbours(string code)
        {
            string[] groups = { "uk ru be", "id ms", "bs hr sr", "cs sk", "da no nb nn", "hi ur mr", "bg mk", "zh yue", "th lo" };
            var g = groups.Select(s => s.Split(' ')).FirstOrDefault(s => s.Contains(code));
            return g == null ? new int[0] : g.Where(c => c != code).Select(IndexOf).Where(i => i >= 0).ToArray();
        }

        /// <summary>The same language, its base ("uz-Cyrl" allows "uz") or, for a plain code, a variant.</summary>
        static bool Allows(string allowed, string code) => Same(allowed, code) || Same(Base(allowed), code) || (Same(Base(allowed), allowed) && Same(allowed, Base(code)));

        /// <summary>A language not allowed hands its probability to the likeliest close one that is, else to "other".</summary>
        float[] Restrict(float[] p, string[] allowed)
        {
            var ok = codes.Select(c => allowed.Any(a => Allows(a, c))).ToArray();
            if (!ok.Contains(true)) return p;
            int other = Array.IndexOf(codes, Other);
            var o = new float[p.Length];
            for (int i = 0; i < p.Length; i++)
            {
                int to = ok[i] || i == other ? i : close[i].Where(j => ok[j]).OrderByDescending(j => p[j]).DefaultIfEmpty(other).First();
                if (to >= 0) o[to] += p[i];
            }
            float sum = o.Sum();
            if (sum > 0f) for (int i = 0; i < o.Length; i++) o[i] /= sum;
            return o;
        }

        #endregion

        /// <summary>Most threads one detection uses. The result does not depend on it.</summary>
        public int Threads { get; set; }

        /// <summary>
        /// The language spoken, or null when there is no speech (or none of the candidates is known). Listens to the first 30 s
        /// of speech; a few seconds are enough.
        /// </summary>
        /// <param name="audio">16 kHz mono samples in -1..1.</param>
        /// <param name="candidates">
        /// The languages it can be, such as those of a recognizer; the answer is one of them. None: all. Variants of a language
        /// sound the same, so the first one listed is the answer.
        /// </param>
        public DetectedLanguage Detect(float[] audio, IEnumerable<string> candidates = null) => Rank(audio, candidates).FirstOrDefault();

        /// <summary>The candidates that are known, the likeliest first; empty when there is no speech.</summary>
        public IReadOnlyList<DetectedLanguage> Rank(float[] audio, IEnumerable<string> candidates = null)
        {
            if (audio == null) throw new ArgumentNullException(nameof(audio));
            var list = candidates == null ? new string[0] : candidates.ToArray();
            int saved = Work.Threads;
            Work.Threads = Threads;
            try
            {
                var speech = Speech(audio);
                if (speech.Length == 0) return new DetectedLanguage[0];
                var p = Restrict(Predict(speech), list);
                var r = new List<DetectedLanguage>();
                foreach (int i in Enumerable.Range(0, p.Length).OrderByDescending(i => p[i]))
                {
                    string code = codes[i];
                    if (list.Length > 0)
                    {
                        string listed = list.FirstOrDefault(c => Allows(c, code));
                        if (listed == null) continue;
                        if (listed.Length >= code.Length) code = listed;        // the more exact of the two
                    }
                    else if (code == Other || code == "nospeech") continue;
                    r.Add(new DetectedLanguage(code, p[i]));
                }
                return r;
            }
            finally { Work.Threads = saved; }
        }

        /// <summary>The speech in the audio, with 0.2 s around each stretch, end to end.</summary>
        internal float[] Speech(float[] x)
        {
            const int least = 4000, silence = 1600, pad = 3200;
            var found = new List<int[]>();
            Action<int, int> add = (a, b) =>
            {
                if (b - a < least) return;
                a = Math.Max(0, a - pad);
                b = Math.Min(x.Length, b + pad);
                if (found.Count > 0 && a <= found[found.Count - 1][1]) found[found.Count - 1][1] = b;
                else found.Add(new[] { a, b });
            };
            var st = new Vad.State();
            int start = -1, quiet = -1, at = 0;
            for (; at + Vad.Chunk <= x.Length && found.Sum(f => f[1] - f[0]) < Longest + 2 * pad; at += Vad.Chunk)
            {
                float p = vad.Next(st, x, at);
                if (start < 0)
                {
                    if (p > 0.5f) start = at;
                    quiet = -1;
                }
                else if (p > 0.35f) quiet = -1;
                else
                {
                    if (quiet < 0) quiet = at;
                    if (at + Vad.Chunk - quiet < silence) continue;
                    add(start, quiet);
                    start = quiet = -1;
                }
            }
            if (start >= 0) add(start, quiet < 0 ? at : quiet);
            return found.SelectMany(f => new ArraySegment<float>(x, f[0], f[1] - f[0])).ToArray();
        }

        #region Model

        internal float[] Predict(float[] audio)
        {
            int n = Math.Min(audio.Length, Longest), padded = Math.Max(1, (n + 2 * Hop - 1) / (2 * Hop)) * 2 * Hop;
            var x = new float[padded];
            Array.Copy(audio, x, n);
            Buffers.Current = new Buffers();
            try { return Classify(LogMel(x), padded / Hop, Math.Max(1, n / (2 * Hop))); }
            finally { Buffers.Current = null; }
        }

        static readonly float[] window = Table(i => 0.5 - 0.5 * Math.Cos(2 * Math.PI * i / Fft));
        static readonly float[] cos = Table(i => Math.Cos(2 * Math.PI * i / Fft)), sin = Table(i => -Math.Sin(2 * Math.PI * i / Fft));

        static float[] Table(Func<int, double> f) => Enumerable.Range(0, Fft).Select(i => (float)f(i)).ToArray();

        /// <summary>The Fourier transform of n = 400 / step values of x taken every `step` ones.</summary>
        static void Transform(float* x, int step, float* re, float* im)
        {
            int n = Fft / step;
            if (n == 1)
            {
                *re = *x;
                *im = 0f;
                return;
            }
            int p = n % 2 == 0 ? 2 : 5, m = n / p;
            for (int i = 0; i < p; i++) Transform(x + i * step, step * p, re + i * m, im + i * m);
            float* a = stackalloc float[5], b = stackalloc float[5];
            for (int k = 0; k < m; k++)
            {
                for (int i = 0; i < p; i++)
                {
                    float c = cos[i * k * step], s = sin[i * k * step], u = re[i * m + k], v = im[i * m + k];
                    a[i] = u * c - v * s;
                    b[i] = u * s + v * c;
                }
                for (int j = 0; j < p; j++)
                {
                    float u = a[0], v = b[0];
                    for (int i = 1; i < p; i++)
                    {
                        int t = i * j % p * (Fft / p);
                        u += a[i] * cos[t] - b[i] * sin[t];
                        v += a[i] * sin[t] + b[i] * cos[t];
                    }
                    re[j * m + k] = u;
                    im[j * m + k] = v;
                }
            }
        }

        /// <summary>Whisper's features: frames x mels.</summary>
        float[] LogMel(float[] x)
        {
            int frames = x.Length / Hop, last = x.Length - 1;
            var power = new float[frames * Bins];
            Work.For((frames + 63) / 64, b =>
            {
                float* w = stackalloc float[Fft], re = stackalloc float[Fft], im = stackalloc float[Fft];
                for (int t = b * 64; t < Math.Min(frames, b * 64 + 64); t++)
                {
                    for (int i = 0; i < Fft; i++)
                    {
                        int s = Math.Abs(t * Hop - Fft / 2 + i);
                        if (s > last) s = Math.Max(0, 2 * last - s);
                        w[i] = x[s] * window[i];
                    }
                    Transform(w, 1, re, im);
                    for (int i = 0; i < Bins; i++) power[t * Bins + i] = re[i] * re[i] + im[i] * im[i];
                }
            });
            var o = melFilters.Apply(power, 0, frames);
            float max = float.MinValue;
            for (int i = 0; i < o.Length; i++)
            {
                o[i] = (float)Math.Log10(Math.Max(o[i], 1e-10f));
                max = Math.Max(max, o[i]);
            }
            for (int i = 0; i < o.Length; i++) o[i] = (Math.Max(o[i], max - 8f) + 4f) / 4f;
            return o;
        }

        /// <summary>A convolution over 3 frames, and GELU.</summary>
        static float[] Convolve(Linear l, float[] x, int channels, int frames, int stride)
        {
            int t = x.Length / channels;
            var col = new float[frames * channels * 3];
            for (int i = 0; i < frames; i++)
                for (int j = 0; j < 3; j++)
                {
                    int s = i * stride + j - 1;
                    if (s < 0 || s >= t) continue;
                    for (int c = 0; c < channels; c++) col[(i * channels + c) * 3 + j] = x[s * channels + c];
                }
            var o = l.Apply(col, 0, frames);
            Gelu(o);
            return o;
        }

        static void Gelu(float[] x)
        {
            const int part = 16384;
            Work.For((x.Length + part - 1) / part, b =>
            {
                fixed (float* p = x) MathF32.Gelu(p + b * part, Math.Min(part, x.Length - b * part));
            });
        }

        float[] Classify(float[] mel, int frames, int valid)
        {
            int t = frames / 2;
            var x = Convolve(conv2, Convolve(conv1, mel, mels, frames, 1), dim, t, 2);
            MathF32.Add(x, 0, positions, 0, x.Length);
            for (int i = 0; i < layers.Length; i++) x = Forward(layers[i], x, t, i + 1 < layers.Length ? t : valid);
            outNorm.Apply(x);

            // attention pooling over the frames that hold audio
            var w = new float[valid];
            for (int i = 0; i < valid; i++)
            {
                w[i] = poolBias;
                for (int j = 0; j < dim; j++) w[i] += x[i * dim + j] * pool[j];
            }
            var y = new float[dim];
            fixed (float* wp = w, xp = x, yp = y)
            {
                MathF32.Softmax(wp, valid);
                for (int i = 0; i < valid; i++) MathF32.Axpy(yp, w[i], xp + i * dim, dim);
            }
            poolNorm.Apply(y);
            var p = head.Apply(y, 0, 1);
            fixed (float* pp = p) MathF32.Softmax(pp, p.Length);
            return p;
        }

        /// <summary>One transformer layer over t rows; the first `rows` rows of its output.</summary>
        float[] Forward(Layer l, float[] x, int t, int rows)
        {
            int d = dim, dh = d / heads;
            var h = (float[])x.Clone();
            l.Norm1.Apply(h);
            var qkv = l.Qkv.Apply(h, 0, t);
            var sum = new float[rows * d];
            Work.For(heads, k =>
            {
                var q = Buffers.Rent(rows * dh);
                for (int i = 0; i < rows; i++) Buffer.BlockCopy(qkv, (i * 3 * d + k * dh) * 4, q, i * dh * 4, dh * 4);
                var keys = Linear.FromStridedRows(qkv, d + k * dh, t, dh, 3 * d);
                var a = keys.Apply(q, 0, rows);
                keys.Release();
                fixed (float* p = a) for (int i = 0; i < rows; i++) MathF32.Softmax(p + i * t, t);
                var values = Linear.FromStridedCols(qkv, 2 * d + k * dh, t, dh, 3 * d);
                var r = values.Apply(a, 0, rows);
                values.Release();
                for (int i = 0; i < rows; i++) Buffer.BlockCopy(r, i * dh * 4, sum, (i * d + k * dh) * 4, dh * 4);
                Buffers.Return(q);
                Buffers.Return(a);
                Buffers.Return(r);
            });
            Array.Resize(ref x, rows * d);
            MathF32.Add(x, 0, l.Out.Apply(sum, 0, rows), 0, x.Length);
            h = (float[])x.Clone();
            l.Norm2.Apply(h);
            var f = l.Ff1.Apply(h, 0, rows);
            Gelu(f);
            MathF32.Add(x, 0, l.Ff2.Apply(f, 0, rows), 0, x.Length);
            return x;
        }

        #endregion
    }
}
