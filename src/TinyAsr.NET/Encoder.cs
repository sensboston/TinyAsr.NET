using System;
using System.IO;

namespace TinyAsr
{
    /// <summary>
    /// Zipformer2 encoder run over a whole segment (full context). Activations are row-major: frames x channels.
    /// </summary>
    internal sealed unsafe class Encoder
    {
        const int FW = 19;      // frequency width after the front-end convolutions
        const int C3 = 128;     // their output channels

        readonly Stack[] stacks;
        readonly float[] outDown;
        readonly int posDim;
        readonly Linear conv0, conv1, conv2, point1, point2, embedOut;
        readonly float[] depthW, depthB;
        readonly BiasNorm embedNorm;

        /// <summary>Width of the first stack (what the language vector is added to) and of the output.</summary>
        public readonly int InputDim, OutputDim;

        #region Parts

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

            public void AddTo(float[] x, int t, float[] weights)
            {
                var v = input.Apply(x, 0, t);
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
            public void AddTo(float[] x, int t, float[] weights)
            {
                var z = input.Apply(x, 0, t);
                var s = Buffers.Rent(t * hid);
                fixed (float* zp = z, sp = s)
                    for (int i = 0; i < t; i++) MathF32.MulTanh(sp + i * hid, zp + (3 * i + 1) * hid, zp + 3 * i * hid, hid);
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

            public void AddTo(float[] x, int t)
            {
                int d = dim, k = kernel, lp = k / 2;
                var z = input.Apply(x, 0, t);
                var pad = Buffers.Rent((t + lp) * d);       // the gated input after lp rows of silence
                Array.Clear(pad, 0, lp * d);
                fixed (float* zp = z, pp = pad)
                    for (int i = 0; i < t; i++) MathF32.MulSigmoid(pp + (lp + i) * d, zp + 2 * i * d, zp + (2 * i + 1) * d, d);
                Buffers.Return(z);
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

            /// <summary>Attention weights: heads x t x t. pe: encodings of the relative positions -(t - 1) .. t - 1.</summary>
            public float[] Weights(float[] x, int t, float[] pe)
            {
                int h = heads, w = input.N, qdim = h * qd, np = 2 * t - 1;
                var y = input.Apply(x, 0, t);
                var p = pos.Apply(pe, 0, np);
                var o = Buffers.Rent(h * t * t);
                Work.For(h, hh =>
                {
                    var q = Buffers.Rent(t * qd);
                    for (int i = 0; i < t; i++) Buffer.BlockCopy(y, (i * w + hh * qd) * 4, q, i * qd * 4, qd * 4);
                    var keys = Linear.FromStridedRows(y, qdim + hh * qd, t, qd, w);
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
                            for (int c = 0; c < pd; c++) MathF32.Axpy(cp + i * t, y[i * w + 2 * qdim + hh * pd + c], pp + c * np + t - 1 - i, t);
                            MathF32.Softmax(cp + i * t, t);
                        }
                    Buffer.BlockCopy(content, 0, o, hh * t * t * 4, t * t * 4);
                    Buffers.Return(pt);
                    Buffers.Return(content);
                });
                Buffers.Return(y);
                Buffers.Return(p);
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

            public void Forward(float[] x, int t, float[] pe)
            {
                var orig = Buffers.Rent(x.Length);
                Buffer.BlockCopy(x, 0, orig, 0, x.Length * 4);
                var w = attention.Weights(x, t, pe);
                ff1.AddTo(x, t);
                nonlin.AddTo(x, t, w);
                sa1.AddTo(x, t, w);
                cv1.AddTo(x, t);
                ff2.AddTo(x, t);
                BypassRows(x, orig, bypassMid);
                sa2.AddTo(x, t, w);
                cv2.AddTo(x, t);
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

            public float[] Forward(float[] x, int t)
            {
                if (ds == 1)
                {
                    Run(x, t);
                    return x;
                }
                int dt;
                var y = Downsample(x, t, Dim, down, out dt);
                Run(y, dt);
                var up = Buffers.Rent(t * Dim);
                for (int i = 0; i < t; i++) Buffer.BlockCopy(y, i / ds * Dim * 4, up, i * Dim * 4, Dim * 4);
                BypassRows(up, x, combine);
                Buffers.Return(x);
                Buffers.Return(y);
                return up;
            }

            void Run(float[] x, int t)
            {
                var pe = new float[(2 * t - 1) * posDim];
                for (int i = 0; i < 2 * t - 1; i++) RelativePosition(i - (t - 1), posDim, pe, i * posDim);
                foreach (var l in layers) l.Forward(x, t, pe);
            }
        }

        #endregion

        #region Shared steps

        /// <summary>x += y; y is not used afterwards.</summary>
        static void AddAll(float[] x, float[] y)
        {
            MathF32.Add(x, 0, y, 0, y.Length);
            Buffers.Return(y);
        }

        static void BypassRows(float[] x, float[] orig, float[] scale)
        {
            int d = scale.Length;
            fixed (float* xp = x, op = orig, sp = scale)
                for (int i = 0; i + d <= x.Length; i += d) MathF32.Bypass(xp + i, op + i, sp, d);
        }

        /// <summary>Per head: attention weights (t x t) times values (t x d); output t x heads * d.</summary>
        static float[] Weighted(float[] weights, int heads, int t, float[] v, int d)
        {
            int vd = heads * d;
            var o = Buffers.Rent(t * vd);
            Work.For(heads, h =>
            {
                var values = Linear.FromStridedCols(v, h * d, t, d, vd);
                var y = values.Apply(weights, h * t * t, t);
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

        public Encoder(ModelFile w)
        {
            posDim = w.Setting("pos_dim", 2, 1024);
            stacks = new Stack[w.Setting("n_stacks", 1, 16)];
            for (int s = 0; s < stacks.Length; s++)
            {
                stacks[s] = new Stack(w, s, posDim);
                OutputDim = Math.Max(OutputDim, stacks[s].Dim);
            }
            InputDim = stacks[0].Dim;
            outDown = SoftmaxOf(w.Floats(w.Get("encoder.downsample_output.bias")));

            const string e = "encoder_embed.";
            conv0 = Conv3(w, e + "conv.0", 8, 1);
            conv1 = Conv3(w, e + "conv.4", 32, 8);
            conv2 = Conv3(w, e + "conv.7", C3, 32);
            depthW = w.Transposed(e + "convnext.depthwise_conv.weight", C3, 49);
            depthB = w.Vec(e + "convnext.depthwise_conv.bias", C3);
            point1 = w.Linear(e + "convnext.pointwise_conv1", true, 0, C3);
            point2 = w.Linear(e + "convnext.pointwise_conv2", true, C3, point1.N);
            // the file's columns are (channel, frequency), the activations here (frequency, channel)
            embedOut = w.Matrix(e + "out.weight", InputDim, FW * C3, p => p % C3 * FW + p / C3, true);
            embedOut.Bias = w.Vec(e + "out.bias", InputDim);
            embedNorm = new BiasNorm(w, e + "out_norm", InputDim);
        }

        /// <summary>A 3 x 3 convolution as a matrix over (tap, channel) columns.</summary>
        static Linear Conv3(ModelFile w, string k, int cout, int cin)
        {
            var l = w.Matrix(k + ".weight", cout, 9 * cin, p => p % cin * 9 + p / cin);
            l.Bias = w.Vec(k + ".bias", cout);
            return l;
        }

        #region Front end

        /// <summary>
        /// 3 x 3 convolution and SwooshR over a channels-last image t x f x cin; pf: frequency padding, pad: rows of
        /// zeros around the output.
        /// </summary>
        static float[] Convolve(float[] x, ref int t, ref int f, int cin, Linear l, int st, int sf, int pf, int pad)
        {
            int to = (t - 3) / st + 1, fo = (f + 2 * pf - 3) / sf + 1, n = l.N, fin = f;
            var y = new float[(to + 2 * pad) * fo * n];
            int block = Math.Max(1, (1 << 16) / (fo * 9 * cin));        // time rows at a time, to stay in the cache
            Work.For((to + block - 1) / block, b =>
            {
                int i0 = b * block, nb = Math.Min(block, to - i0);
                var col = Buffers.RentZeros(nb * fo * 9 * cin);
                fixed (float* xp = x, cp = col)
                {
                    float* o = cp;
                    for (int i = i0; i < i0 + nb; i++)
                        for (int j = 0; j < fo; j++)
                            for (int a = 0; a < 3; a++)
                                for (int c = 0; c < 3; c++, o += cin)
                                {
                                    int ff = j * sf + c - pf;
                                    if (ff < 0 || ff >= fin) continue;
                                    float* s = xp + ((i * st + a) * fin + ff) * cin;
                                    for (int q = 0; q < cin; q++) o[q] = s[q];
                                }
                }
                var r = l.Apply(col, 0, nb * fo);
                MathF32.SwooshR(r);
                Buffer.BlockCopy(r, 0, y, (pad + i0) * fo * n * 4, r.Length * 4);
                Buffers.Return(col);
                Buffers.Return(r);
            });
            t = to;
            f = fo;
            return y;
        }

        /// <summary>ConvNeXt; rows has 3 rows of context before and after the t wanted.</summary>
        float[] ConvNext(float[] rows, int t)
        {
            const int row = FW * C3, block = 4;
            var z = new float[t * row];
            Work.For((t + block - 1) / block, b =>
            {
                int i0 = b * block, nb = Math.Min(block, t - i0);
                var y = Buffers.Rent(nb * row);
                fixed (float* yp = y, rp = rows, wp = depthW, bp = depthB)
                    for (int i = 0; i < nb; i++)
                        for (int f = 0; f < FW; f++)
                        {
                            float* a = yp + i * row + f * C3;
                            int f0 = Math.Max(0, 3 - f), f1 = Math.Min(7, FW + 3 - f);
                            for (int dt = 0; dt < 7; dt++)
                                MathF32.Taps(a, dt == 0 ? bp : a, wp + (dt * 7 + f0) * C3, rp + (i0 + i + dt) * row + (f + f0 - 3) * C3, f1 - f0, C3);
                        }
                var h = point1.Apply(y, 0, nb * FW);
                MathF32.SwooshL(h);
                var r = point2.Apply(h, 0, nb * FW);
                MathF32.Add(r, 0, rows, (3 + i0) * row, nb * row);
                Buffer.BlockCopy(r, 0, z, i0 * row * 4, r.Length * 4);
                Buffers.Return(y);
                Buffers.Return(h);
                Buffers.Return(r);
            });
            return z;
        }

        #endregion

        /// <summary>Features (t x 80) to encoder frames at 25 Hz (te x OutputDim).</summary>
        public float[] Encode(float[] feats, int t, float[] language, out int te)
        {
            Buffers.Current = new Buffers();
            try { return Run(feats, t, language, out te); }
            finally { Buffers.Current = null; }
        }

        float[] Run(float[] feats, int t, float[] language, out int te)
        {
            int f = Fbank.Bins;
            var x = Convolve(feats, ref t, ref f, 1, conv0, 1, 1, 1, 0);
            x = Convolve(x, ref t, ref f, 8, conv1, 2, 2, 0, 0);
            x = Convolve(x, ref t, ref f, 32, conv2, 1, 2, 0, 3);
            if (f != FW) throw new InvalidDataException("model file: unexpected front end");
            x = embedOut.Apply(ConvNext(x, t), 0, t);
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
                x = outs[s] = stacks[s].Forward(y, t);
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
    }
}
