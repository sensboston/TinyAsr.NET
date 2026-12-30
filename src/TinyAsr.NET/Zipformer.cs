using System;

namespace TinyAsr
{
    /// <summary>
    /// Zipformer2: over a whole segment (full context) or in chunks, with the state of every layer kept between them.
    /// </summary>
    internal sealed unsafe class Zipformer : Encoder
    {
        readonly Stack[] stacks;
        readonly float[] outDown;
        readonly int posDim;
        readonly BiasNorm embedNorm;

        #region Parts

        /// <summary>What a layer keeps of the audio before the chunk; null for a whole segment.</summary>
        sealed class LayerState
        {
            public float[] Keys, Nonlin, Values1, Values2, Conv1, Conv2;
        }

        /// <summary>The state followed by the new rows; the end of it becomes the new state.</summary>
        static float[] AfterState(float[] state, float[] rows)
        {
            var all = Buffers.Rent(state.Length + rows.Length);
            Buffer.BlockCopy(state, 0, all, 0, state.Length * 4);
            Buffer.BlockCopy(rows, 0, all, state.Length * 4, rows.Length * 4);
            Buffer.BlockCopy(all, rows.Length * 4, state, 0, state.Length * 4);
            Buffers.Return(rows);
            return all;
        }

        sealed class BiasNorm
        {
            readonly float[] bias;
            readonly float scale;

            public BiasNorm(ModelFile w, string k, int dim)
            {
                bias = w.Vec(k + ".bias", dim);
                scale = MathF32.Exp(w.Scalar(k + ".log_scale"));
            }

            /// <summary>x * exp(log_scale) / rms(x - bias), per row.</summary>
            public void Apply(float[] x)
            {
                int d = bias.Length;
                fixed (float* p = x, b = bias)
                    for (int i = 0; i + d <= x.Length; i += d)
                        MathF32.Scale(p + i, scale / (float)Math.Sqrt(MathF32.SumDiffSq(p + i, b, d) / d), d);
            }
        }

        sealed class FeedForward
        {
            readonly Linear input, output;

            public FeedForward(ModelFile w, string k, int dim)
            {
                input = w.Linear(k + ".in_proj", true, 0, dim);
                output = w.Linear(k + ".out_proj", true, dim, input.N);
            }

            public void AddTo(float[] x, int t)
            {
                var h = input.Apply(x, 0, t);
                MathF32.SwooshL(h);
                AddAll(x, output.Apply(h, 0, t));
                Buffers.Return(h);
            }
        }

        sealed class SelfAttention
        {
            readonly Linear input, output;
            readonly int heads;

            public SelfAttention(ModelFile w, string k, int dim, int heads)
            {
                this.heads = heads;
                input = w.Linear(k + ".in_proj", true, 0, dim);
                if (input.N % heads != 0) throw ModelFile.BadShape(k);
                output = w.Linear(k + ".out_proj", true, dim, input.N);
            }

            public int Width => input.N;

            public void AddTo(float[] x, int t, float[] weights, float[] state)
            {
                var v = input.Apply(x, 0, t);
                if (state != null) v = AfterState(state, v);
                var y = Weighted(weights, heads, t, v, input.N / heads);
                AddAll(x, output.Apply(y, 0, t));
                Buffers.Return(v);
                Buffers.Return(y);
            }
        }

        sealed class NonlinAttention
        {
            readonly Linear input, output;
            readonly int hid;

            public NonlinAttention(ModelFile w, string k, int dim)
            {
                hid = 3 * dim / 4;
                input = w.Linear(k + ".in_proj", true, 3 * hid, dim);
                output = w.Linear(k + ".out_proj", true, dim, hid);
            }

            /// <summary>Uses head 0 of the attention weights.</summary>
            public int Width => hid;

            public void AddTo(float[] x, int t, float[] weights, float[] state)
            {
                var z = input.Apply(x, 0, t);
                var s = Buffers.Rent(t * hid);
                fixed (float* zp = z, sp = s)
                    for (int i = 0; i < t; i++) MathF32.MulTanh(sp + i * hid, zp + (3 * i + 1) * hid, zp + 3 * i * hid, hid);
                if (state != null) s = AfterState(state, s);
                var o = Weighted(weights, 1, t, s, hid);
                fixed (float* zp = z, op = o)
                    for (int i = 0; i < t; i++) MathF32.Mul(op + i * hid, zp + (3 * i + 2) * hid, hid);
                AddAll(x, output.Apply(o, 0, t));
                Buffers.Return(z);
                Buffers.Return(s);
                Buffers.Return(o);
            }
        }

        sealed class Convolution
        {
            readonly Linear input, output;
            readonly float[] causalW, causalB, chunkW, chunkB;      // taps x dim
            readonly float[] edge;                                  // 2 x kernel x dim
            readonly int dim, kernel;

            public Convolution(ModelFile w, string k, int dim, int kernel)
            {
                this.dim = dim;
                this.kernel = kernel;
                string c = k + ".depthwise_conv.";
                input = w.Linear(k + ".in_proj", true, 2 * dim, dim);
                causalW = w.Transposed(c + "causal_conv.weight", dim, kernel / 2 + 1);
                causalB = w.Vec(c + "causal_conv.bias", dim);
                chunkW = w.Transposed(c + "chunkwise_conv.weight", dim, kernel);
                chunkB = w.Vec(c + "chunkwise_conv.bias", dim);
                var s = w.Vec(c + "chunkwise_conv_scale", 2 * dim * kernel);
                edge = new float[s.Length];
                for (int side = 0; side < 2; side++)
                    Array.Copy(ModelFile.Transpose(s, side * dim * kernel, dim, kernel), 0, edge, side * dim * kernel, dim * kernel);
                output = w.Linear(k + ".out_proj", true, dim, dim);
            }

            public int StateSize => kernel / 2 * dim;

            public void AddTo(float[] x, int t, float[] state)
            {
                int d = dim, k = kernel, lp = k / 2;
                var z = input.Apply(x, 0, t);
                var pad = Buffers.Rent((t + lp) * d);       // the gated input after lp rows of silence or of the past
                if (state == null) Array.Clear(pad, 0, lp * d);
                else Buffer.BlockCopy(state, 0, pad, 0, lp * d * 4);
                fixed (float* zp = z, pp = pad)
                    for (int i = 0; i < t; i++) MathF32.MulSigmoid(pp + (lp + i) * d, zp + 2 * i * d, zp + (2 * i + 1) * d, d);
                Buffers.Return(z);
                if (state != null) Buffer.BlockCopy(pad, t * d * 4, state, 0, lp * d * 4);
                var y = Buffers.Rent(t * d);
                int parts = Math.Min(Work.Threads, t);
                Work.For(parts, i => Depthwise(pad, y, t, t * i / parts, t * (i + 1) / parts));
                MathF32.SwooshR(y);
                AddAll(x, output.Apply(y, 0, t));
                Buffers.Return(pad);
                Buffers.Return(y);
            }

            void Depthwise(float[] pad, float[] y, int t, int from, int to)
            {
                int d = dim, k = kernel, lp = k / 2;
                var tmp = new float[d];
                fixed (float* yp = y, pp = pad, bp = tmp, cw = causalW, cb = causalB, kw = chunkW, kb = chunkB, ep = edge)
                {
                    float* g = pp + lp * d;
                    for (int i = from; i < to; i++)
                    {
                        float* a = yp + i * d;
                        MathF32.Taps(a, cb, cw, pp + i * d, lp + 1, d);
                        // the centred kernel: zero outside the segment, scaled near its edges
                        int u0 = Math.Max(0, lp - i), u1 = Math.Min(k, t + lp - i);
                        MathF32.Taps(bp, kb, kw + u0 * d, g + (i + u0 - lp) * d, u1 - u0, d);
                        int l = i < k ? i : -1, r = i >= t - k ? i - (t - k) : -1;
                        float* le = l < 0 ? null : ep + l * d, re = r < 0 ? null : ep + (k + r) * d;
                        if (le == null && re == null) MathF32.Add(a, bp, d);
                        else
                            for (int c = 0; c < d; c++) a[c] += bp[c] * (1f + (le == null ? 0f : le[c]) + (re == null ? 0f : re[c]));
                    }
                }
            }
        }

        sealed class Attention
        {
            readonly Linear input, pos;
            readonly int heads, qd, pd;

            public Attention(ModelFile w, string k, int dim, int heads, int qd, int pd, int posDim)
            {
                this.heads = heads;
                this.qd = qd;
                this.pd = pd;
                input = w.Linear(k + ".in_proj", true, heads * (2 * qd + pd), dim);
                pos = w.Linear(k + ".linear_pos", false, heads * pd, posDim);
            }

            public int KeyWidth => heads * qd;

            /// <summary>
            /// Attention weights: heads x t x (left + t). pe: encodings of the relative positions -(left + t - 1) .. t - 1;
            /// state: the last `left` keys, of which the first `empty` hold no audio yet.
            /// </summary>
            public float[] Weights(float[] x, int t, float[] pe, float[] state, int left, int empty)
            {
                int h = heads, w = input.N, qdim = h * qd, tk = left + t, np = left + 2 * t - 1;
                var y = input.Apply(x, 0, t);
                var p = pos.Apply(pe, 0, np);
                float[] past = null;
                if (state != null)
                {
                    past = Buffers.Rent(t * qdim);
                    for (int i = 0; i < t; i++) Buffer.BlockCopy(y, (i * w + qdim) * 4, past, i * qdim * 4, qdim * 4);
                    past = AfterState(state, past);
                }
                var o = Buffers.Rent(h * t * tk);
                Work.For(h, hh =>
                {
                    var q = Buffers.Rent(t * qd);
                    for (int i = 0; i < t; i++) Buffer.BlockCopy(y, (i * w + hh * qd) * 4, q, i * qd * 4, qd * 4);
                    var keys = past == null ? Linear.FromStridedRows(y, qdim + hh * qd, t, qd, w) : Linear.FromStridedRows(past, hh * qd, tk, qd, qdim);
                    var content = keys.Apply(q, 0, t);
                    keys.Release();
                    Buffers.Return(q);
                    // query i, key j reads relative position t - 1 - i + j: with the encodings transposed, each query
                    // adds pd contiguous runs
                    var pt = Buffers.Rent(pd * np);
                    for (int n = 0; n < np; n++)
                        for (int c = 0; c < pd; c++) pt[c * np + n] = p[(n * h + hh) * pd + c];
                    fixed (float* cp = content, pp = pt)
                        for (int i = 0; i < t; i++)
                        {
                            for (int c = 0; c < pd; c++) MathF32.Axpy(cp + i * tk, y[i * w + 2 * qdim + hh * pd + c], pp + c * np + t - 1 - i, tk);
                            for (int j = 0; j < empty; j++) cp[i * tk + j] = -1000f;
                            MathF32.Softmax(cp + i * tk, tk);
                        }
                    Buffer.BlockCopy(content, 0, o, hh * t * tk * 4, t * tk * 4);
                    Buffers.Return(pt);
                    Buffers.Return(content);
                });
                Buffers.Return(y);
                Buffers.Return(p);
                Buffers.Return(past);
                return o;
            }
        }

        sealed class Layer
        {
            readonly Attention attention;
            readonly FeedForward ff1, ff2, ff3;
            readonly NonlinAttention nonlin;
            readonly SelfAttention sa1, sa2;
            readonly Convolution cv1, cv2;
            readonly BiasNorm norm;
            readonly float[] bypass, bypassMid;

            public Layer(ModelFile w, string p, int dim, int heads, int qd, int pd, int posDim, int kernel)
            {
                attention = new Attention(w, p + ".self_attn_weights", dim, heads, qd, pd, posDim);
                ff1 = new FeedForward(w, p + ".feed_forward1", dim);
                ff2 = new FeedForward(w, p + ".feed_forward2", dim);
                ff3 = new FeedForward(w, p + ".feed_forward3", dim);
                nonlin = new NonlinAttention(w, p + ".nonlin_attention", dim);
                sa1 = new SelfAttention(w, p + ".self_attn1", dim, heads);
                sa2 = new SelfAttention(w, p + ".self_attn2", dim, heads);
                cv1 = new Convolution(w, p + ".conv_module1", dim, kernel);
                cv2 = new Convolution(w, p + ".conv_module2", dim, kernel);
                norm = new BiasNorm(w, p + ".norm", dim);
                bypass = w.Vec(p + ".bypass.bypass_scale", dim);
                bypassMid = w.Vec(p + ".bypass_mid.bypass_scale", dim);
            }

            public LayerState NewState(int left)
            {
                return new LayerState
                {
                    Keys = new float[left * attention.KeyWidth], Nonlin = new float[left * nonlin.Width],
                    Values1 = new float[left * sa1.Width], Values2 = new float[left * sa2.Width],
                    Conv1 = new float[cv1.StateSize], Conv2 = new float[cv2.StateSize]
                };
            }

            public void Forward(float[] x, int t, float[] pe, LayerState state, int left, int empty)
            {
                var orig = Buffers.Rent(x.Length);
                Buffer.BlockCopy(x, 0, orig, 0, x.Length * 4);
                var w = attention.Weights(x, t, pe, state?.Keys, left, empty);
                ff1.AddTo(x, t);
                nonlin.AddTo(x, t, w, state?.Nonlin);
                sa1.AddTo(x, t, w, state?.Values1);
                cv1.AddTo(x, t, state?.Conv1);
                ff2.AddTo(x, t);
                BypassRows(x, orig, bypassMid);
                sa2.AddTo(x, t, w, state?.Values2);
                cv2.AddTo(x, t, state?.Conv2);
                ff3.AddTo(x, t);
                norm.Apply(x);
                BypassRows(x, orig, bypass);
                Buffers.Return(orig);
                Buffers.Return(w);
            }
        }

        sealed class Stack
        {
            public readonly int Dim;
            readonly int ds, posDim;
            readonly Layer[] layers;
            readonly float[] down, combine;

            public Stack(ModelFile w, int s, int posDim)
            {
                this.posDim = posDim;
                Dim = w.Setting("encoder_dim." + s, 4, 4096);
                ds = w.Setting("downsampling_factor." + s, 1, 64);
                layers = new Layer[w.Setting("num_encoder_layers." + s, 1, 64)];
                int heads = w.Setting("num_heads." + s, 1, 64), qd = w.Setting("query_head_dim." + s, 1, 1024);
                int pd = w.Setting("pos_head_dim." + s, 1, 1024), kernel = w.Setting("cnn_module_kernel." + s, 1, 255);
                string b = "encoder.encoders." + s;
                for (int l = 0; l < layers.Length; l++)
                    layers[l] = new Layer(w, b + (ds == 1 ? "" : ".encoder") + ".layers." + l, Dim, heads, qd, pd, posDim, kernel);
                if (ds == 1) return;
                down = SoftmaxOf(w.Vec(b + ".downsample.bias", ds));
                combine = w.Vec(b + ".out_combiner.bypass_scale", Dim);
            }

            public LayerState[] NewState(int left) => Array.ConvertAll(layers, l => l.NewState(left / ds));

            /// <summary>left, empty: frames at 50 Hz kept from before, and how many of them hold no audio yet.</summary>
            public float[] Forward(float[] x, int t, LayerState[] state, int left, int empty)
            {
                left /= ds;
                empty = (empty + ds - 1) / ds;
                if (ds == 1)
                {
                    Run(x, t, state, left, empty);
                    return x;
                }
                int dt;
                var y = Downsample(x, t, Dim, down, out dt);
                Run(y, dt, state, left, empty);
                var up = Buffers.Rent(t * Dim);
                for (int i = 0; i < t; i++) Buffer.BlockCopy(y, i / ds * Dim * 4, up, i * Dim * 4, Dim * 4);
                BypassRows(up, x, combine);
                Buffers.Return(x);
                Buffers.Return(y);
                return up;
            }

            void Run(float[] x, int t, LayerState[] state, int left, int empty)
            {
                int np = left + 2 * t - 1;
                var pe = new float[np * posDim];
                for (int i = 0; i < np; i++) RelativePosition(i - (left + t - 1), posDim, pe, i * posDim);
                for (int l = 0; l < layers.Length; l++)
                {
                    Work.Cancellation.ThrowIfCancellationRequested();
                    layers[l].Forward(x, t, pe, state?[l], left, empty);
                }
            }
        }

        #endregion

        #region Shared steps

        static void BypassRows(float[] x, float[] orig, float[] scale)
        {
            int d = scale.Length;
            fixed (float* xp = x, op = orig, sp = scale)
                for (int i = 0; i + d <= x.Length; i += d) MathF32.Bypass(xp + i, op + i, sp, d);
        }

        /// <summary>Per head: attention weights (t x tk) times values (tk x d); output t x heads * d.</summary>
        static float[] Weighted(float[] weights, int heads, int t, float[] v, int d)
        {
            int vd = heads * d, tk = v.Length / vd;
            var o = Buffers.Rent(t * vd);
            Work.For(heads, h =>
            {
                var values = Linear.FromStridedCols(v, h * d, tk, d, vd);
                var y = values.Apply(weights, h * t * tk, t);
                values.Release();
                for (int i = 0; i < t; i++) Buffer.BlockCopy(y, i * d * 4, o, (i * vd + h * d) * 4, d * 4);
                Buffers.Return(y);
            });
            return o;
        }

        static float[] SoftmaxOf(float[] b)
        {
            var r = (float[])b.Clone();
            fixed (float* p = r) MathF32.Softmax(p, r.Length);
            return r;
        }

        /// <summary>Weighted sums of w.Length consecutive rows, the last row repeated as padding.</summary>
        static float[] Downsample(float[] x, int t, int d, float[] w, out int dt)
        {
            int ds = w.Length;
            dt = (t + ds - 1) / ds;
            var o = Buffers.RentZeros(dt * d);
            fixed (float* xp = x, op = o)
                for (int i = 0; i < dt; i++)
                    for (int k = 0; k < ds; k++) MathF32.Axpy(op + i * d, w[k], xp + Math.Min(i * ds + k, t - 1) * d, d);
            return o;
        }

        /// <summary>CompactRelPositionalEncoding of relative position v.</summary>
        static void RelativePosition(int v, int dim, float[] o, int at)
        {
            double cl = Math.Sqrt(dim);
            double xc = cl * Math.Sign(v) * (Math.Log(Math.Abs(v) + cl) - Math.Log(cl));
            double a = Math.Atan(xc / (dim / (2 * Math.PI)));
            for (int f = 0; f < dim / 2; f++)
            {
                o[at + 2 * f] = (float)Math.Cos(a * (f + 1));
                o[at + 2 * f + 1] = (float)Math.Sin(a * (f + 1));
            }
            o[at + dim - 1] = 1f;
        }

        #endregion

        public Zipformer(ModelFile w) : base(w, new[] { 0, 4, 7 }, 8, 32, MathF32.SwooshR, MathF32.SwooshL)
        {
            posDim = w.Setting("pos_dim", 2, 1024);
            stacks = new Stack[w.Setting("n_stacks", 1, 16)];
            for (int s = 0; s < stacks.Length; s++)
            {
                stacks[s] = new Stack(w, s, posDim);
                OutputDim = Math.Max(OutputDim, stacks[s].Dim);
            }
            outDown = SoftmaxOf(w.Floats(w.Get("encoder.downsample_output.bias")));
            embedNorm = new BiasNorm(w, "encoder_embed.out_norm", InputDim);
        }

        protected override float[] Run(float[] feats, int t, float[] language, out int te)
        {
            var rows = Convolutions(feats, ref t, 3);
            return Layers(rows, t, language, null, 0, 0, out te);
        }

        /// <summary>rows: the output of the convolutions with 3 rows of context before and after the t wanted.</summary>
        float[] Layers(float[] rows, int t, float[] language, LayerState[][] state, int left, int empty, out int te)
        {
            var x = Embed(rows, t);
            embedNorm.Apply(x);
            for (int i = 0; i < t; i++) MathF32.Add(x, i * InputDim, language, 0, InputDim);

            var outs = new float[stacks.Length][];
            int cd = InputDim;
            for (int s = 0; s < stacks.Length; s++)
            {
                int d = stacks[s].Dim;
                // cut or zero-pad to the width of this stack; always a copy, as a stack may work in place
                var y = Buffers.RentZeros(t * d);
                for (int i = 0; i < t; i++) Buffer.BlockCopy(x, i * cd * 4, y, i * d * 4, Math.Min(cd, d) * 4);
                x = outs[s] = stacks[s].Forward(y, t, state?[s], left, empty);
                cd = d;
            }

            // the last stack, then the extra channels of earlier, wider ones
            var full = new float[t * OutputDim];
            int od = 0;
            for (int s = stacks.Length - 1; s >= 0; s--)
            {
                int d = stacks[s].Dim;
                if (d <= od) continue;
                for (int i = 0; i < t; i++) Buffer.BlockCopy(outs[s], (i * d + od) * 4, full, (i * OutputDim + od) * 4, (d - od) * 4);
                od = d;
            }
            return Downsample(full, t, OutputDim, outDown, out te);
        }

        #region Stream

        public override EncoderStream Stream(int chunk, int left) => new State(this, left);

        sealed class State : EncoderStream
        {
            readonly Zipformer encoder;
            readonly LayerState[][] layers;
            readonly float[] context = new float[3 * EmbedRow];     // the last rows before ConvNeXt
            readonly int left;
            int processed;

            public State(Zipformer encoder, int left)
            {
                this.encoder = encoder;
                this.left = left;
                layers = Array.ConvertAll(encoder.stacks, s => s.NewState(left));
            }

            protected override float[] Run(float[] feats, float[] language, out int te)
            {
                int n = feats.Length / Fbank.Bins;
                var x = encoder.Convolutions(feats, ref n, 0);
                var rows = AfterRows(x, n);
                int t = n - 3;      // three rows more serve as the context after the chunk
                int empty = Math.Max(0, left - processed);
                processed += t;
                return encoder.Layers(rows, t, language, layers, left, empty, out te);
            }

            float[] AfterRows(float[] x, int n)
            {
                var rows = new float[(3 + n) * EmbedRow];
                Buffer.BlockCopy(context, 0, rows, 0, context.Length * 4);
                Buffer.BlockCopy(x, 0, rows, context.Length * 4, n * EmbedRow * 4);
                Buffer.BlockCopy(rows, (n - 3) * EmbedRow * 4, context, 0, context.Length * 4);
                return rows;
            }
        }

        #endregion
    }
}
