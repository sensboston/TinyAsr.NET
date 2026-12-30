using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

namespace TinyAsr
{
    /// <summary>Silero VAD v5 / v6 (the 16 kHz branch of silero_vad.onnx): speech probability per 512 samples.</summary>
    internal sealed class Vad
    {
        public const int Chunk = 512;
        const int Ctx = 64, H = 128;
        const string Unexpected = "silero_vad.onnx: weights not found (Silero VAD v5 or v6 expected)";

        /// <summary>The running state of one audio stream.</summary>
        internal sealed class State
        {
            public float[] Hidden = new float[H], Cell = new float[H], Context = new float[Ctx];

            public State Copy() => new State { Hidden = (float[])Hidden.Clone(), Cell = (float[])Cell.Clone(), Context = (float[])Context.Clone() };
        }

        static readonly int[] strides = { 1, 2, 2, 1 };
        readonly Linear basis, inputHidden, hiddenHidden;
        readonly Linear[] convs = new Linear[4];
        readonly float[] outW;
        readonly float outB;

        public Vad(byte[] onnx)
        {
            var t = OnnxWeights.Read(onnx);
            string prefix = t.ContainsKey("16k/stft.forward_basis_buffer") ? "16k/" : "If_0_then_branch__Inline_0__";
            Func<string, int, float[]> w = (name, n) =>
            {
                float[] v;
                if (!t.TryGetValue(prefix + name, out v) || v.Length != n) throw new InvalidDataException(Unexpected);
                return v;
            };
            basis = Linear.FromRows(w("stft.forward_basis_buffer", 258 * 256), 258, 256);
            int[] ch = { 129, 128, 64, 64, 128 };
            for (int i = 0; i < 4; i++)
            {
                convs[i] = Linear.FromRows(w("encoder." + i + ".reparam_conv.weight", ch[i + 1] * ch[i] * 3), ch[i + 1], ch[i] * 3);
                convs[i].Bias = w("encoder." + i + ".reparam_conv.bias", ch[i + 1]);
            }
            inputHidden = Linear.FromRows(w("decoder.rnn.weight_ih", 4 * H * H), 4 * H, H);
            inputHidden.Bias = (float[])w("decoder.rnn.bias_ih", 4 * H).Clone();
            MathF32.Add(inputHidden.Bias, 0, w("decoder.rnn.bias_hh", 4 * H), 0, 4 * H);
            hiddenHidden = Linear.FromRows(w("decoder.rnn.weight_hh", 4 * H * H), 4 * H, H);
            outW = w("decoder.decoder.2.weight", H);
            outB = w("decoder.decoder.2.bias", 1)[0];
        }

        /// <summary>Speech probability of the 512 samples of x from `from` on.</summary>
        public float Next(State st, float[] x, int from)
        {
            // the end of the previous chunk + this one, mirrored by 64 samples on the right
            const int n = Ctx + Chunk;
            var a = new float[n + 64];
            Array.Copy(st.Context, a, Ctx);
            Array.Copy(x, from, a, Ctx, Chunk);
            for (int i = 0; i < 64; i++) a[n + i] = a[n - 2 - i];
            Array.Copy(x, from + Chunk - Ctx, st.Context, 0, Ctx);

            int frames = (a.Length - 256) / 128 + 1, ch = 129;
            var win = new float[frames * 256];
            for (int i = 0; i < frames; i++) Array.Copy(a, i * 128, win, i * 256, 256);
            var spec = basis.Apply(win, 0, frames);
            var h = new float[frames * ch];
            for (int i = 0; i < frames; i++)
                for (int k = 0; k < ch; k++)
                {
                    float re = spec[i * 258 + k], im = spec[i * 258 + ch + k];
                    h[i * ch + k] = (float)Math.Sqrt(re * re + im * im);
                }
            for (int c = 0; c < 4; c++)
            {
                int ot = (frames - 1) / strides[c] + 1;
                var col = new float[ot * ch * 3];
                for (int t = 0; t < ot; t++)
                    for (int j = 0; j < 3; j++)
                    {
                        int src = t * strides[c] + j - 1;
                        if (src < 0 || src >= frames) continue;
                        for (int i = 0; i < ch; i++) col[t * ch * 3 + i * 3 + j] = h[src * ch + i];
                    }
                h = convs[c].Apply(col, 0, ot);
                for (int i = 0; i < h.Length; i++) if (h[i] < 0f) h[i] = 0f;
                frames = ot;
                ch = convs[c].N;
            }
            Lstm.Step(inputHidden.Apply(h, 0, 1), hiddenHidden.Apply(st.Hidden, 0, 1), 0, H, st.Hidden, st.Cell);
            float z = outB;
            for (int j = 0; j < H; j++) if (st.Hidden[j] > 0f) z += st.Hidden[j] * outW[j];
            return MathF32.Sigmoid(z);
        }
    }

    internal static class Lstm
    {
        /// <summary>One LSTM step (gate order i, f, g, o) from the input and recurrent products; updates h and c.</summary>
        public static void Step(float[] input, float[] recurrent, int from, int n, float[] h, float[] c)
        {
            for (int j = 0; j < n; j++)
            {
                int a = from + j, b = a + n, g = b + n, o = g + n;
                float cell = MathF32.Sigmoid(input[b] + recurrent[b]) * c[j]
                           + MathF32.Sigmoid(input[a] + recurrent[a]) * MathF32.Tanh(input[g] + recurrent[g]);
                c[j] = cell;
                h[j] = MathF32.Sigmoid(input[o] + recurrent[o]) * MathF32.Tanh(cell);
            }
        }
    }

    /// <summary>Just enough of the ONNX format to take the float weights out of a file, subgraphs included.</summary>
    internal static class OnnxWeights
    {
        struct Field
        {
            public int Number, Type, From, Length;
            public long Value;
        }

        public static Dictionary<string, float[]> Read(byte[] b)
        {
            var found = new Dictionary<string, float[]>();
            bool graph = false;
            foreach (var f in Fields(b, 0, b.Length))
                if (f.Number == 7 && f.Type == 2)
                {
                    Graph(b, f, found, 0);
                    graph = true;
                }
            if (!graph) throw new InvalidDataException("not an ONNX model");
            return found;
        }

        static void Graph(byte[] b, Field g, Dictionary<string, float[]> found, int depth)
        {
            if (depth > 8) throw new InvalidDataException("ONNX model: subgraphs nested too deep");
            foreach (var f in Fields(b, g.From, g.Length))
            {
                if (f.Type != 2) continue;
                if (f.Number == 1) Node(b, f, found, depth);
                else if (f.Number == 5) Tensor(b, f, found, null);
            }
        }

        static void Node(byte[] b, Field n, Dictionary<string, float[]> found, int depth)
        {
            string op = "", output = null;
            var values = new List<Field>();
            foreach (var f in Fields(b, n.From, n.Length))
            {
                if (f.Type != 2) continue;
                if (f.Number == 2 && output == null) output = Encoding.UTF8.GetString(b, f.From, f.Length);
                else if (f.Number == 4) op = Encoding.UTF8.GetString(b, f.From, f.Length);
                else if (f.Number == 5)
                    foreach (var a in Fields(b, f.From, f.Length))
                    {
                        if (a.Type != 2) continue;
                        if (a.Number == 5) values.Add(a);
                        else if (a.Number == 6) Graph(b, a, found, depth + 1);
                    }
            }
            if (op == "Constant" && output != null)
                foreach (var v in values) Tensor(b, v, found, output);
        }

        static void Tensor(byte[] b, Field t, Dictionary<string, float[]> found, string name)
        {
            long type = 0;
            byte[] raw = null;
            var values = new List<float>();
            foreach (var f in Fields(b, t.From, t.Length))
            {
                if (f.Number == 2 && f.Type == 0) type = f.Value;
                else if (f.Number == 8 && f.Type == 2 && name == null) name = Encoding.UTF8.GetString(b, f.From, f.Length);
                else if (f.Number == 9 && f.Type == 2)
                {
                    raw = new byte[f.Length];
                    Buffer.BlockCopy(b, f.From, raw, 0, f.Length);
                }
                else if (f.Number == 4 && f.Type == 5) values.Add(BitConverter.ToSingle(b, f.From));
                else if (f.Number == 4 && f.Type == 2)
                    for (int i = 0; i + 4 <= f.Length; i += 4) values.Add(BitConverter.ToSingle(b, f.From + i));
            }
            if (type != 1 || name == null) return;     // only float weights matter here
            var v = raw == null || raw.Length == 0 ? values.ToArray() : new float[raw.Length / 4];
            if (raw != null && raw.Length > 0) Buffer.BlockCopy(raw, 0, v, 0, v.Length * 4);
            found[name] = v;
        }

        static IEnumerable<Field> Fields(byte[] b, int from, int length)
        {
            int p = from, end = from + length;
            while (p < end)
            {
                long key = Varint(b, ref p, end);
                var f = new Field { Number = (int)(key >> 3), Type = (int)(key & 7) };
                switch (f.Type)
                {
                    case 0: f.Value = Varint(b, ref p, end); break;
                    case 1: f.Length = 8; break;
                    case 2:
                        long n = Varint(b, ref p, end);
                        if (n < 0 || n > end - p) throw new InvalidDataException("ONNX model: truncated");
                        f.Length = (int)n;
                        break;
                    case 5: f.Length = 4; break;
                    default: throw new InvalidDataException("ONNX model: unsupported field type");
                }
                f.From = p;
                if (f.Length > end - p) throw new InvalidDataException("ONNX model: truncated");
                p += f.Length;
                yield return f;
            }
        }

        static long Varint(byte[] b, ref int p, int end)
        {
            long v = 0;
            for (int shift = 0; shift < 64; shift += 7)
            {
                if (p >= end) throw new InvalidDataException("ONNX model: truncated");
                int c = b[p++];
                v |= (long)(c & 127) << shift;
                if ((c & 128) == 0) return v;
            }
            throw new InvalidDataException("ONNX model: bad number");
        }
    }
}
