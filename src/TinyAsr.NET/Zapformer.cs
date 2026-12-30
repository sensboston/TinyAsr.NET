using System;
using System.IO;

namespace TinyAsr
{
    /// <summary>
    /// Zapformer: the encoder of most of the newer models. Every step looks back only, except attention, which sees the
    /// whole segment or, in a stream, its own chunk and those before.
    /// </summary>
    internal sealed unsafe class Zapformer : Encoder
    {
        const int Frequencies = 64;     // of the encoding of relative positions

        readonly Stack[] stacks;
        readonly RmsNorm outNorm;
        readonly int longest, outDown;  // the largest downsampling of a stack; that of the output

        #region Parts

        sealed class RmsNorm
        {
            readonly float scale, eps2;

            public RmsNorm(ModelFile w, string k)
            {
                scale = w.Scalar(k + ".scale");
                float eps = w.Scalar(k + ".eps");
                eps2 = Math.Max(eps * eps, 1e-12f);
            }

            public void Apply(float[] x, int d)
            {
                fixed (float* p = x)
                    for (int i = 0; i + d <= x.Length; i += d)
                        MathF32.Scale(p + i, scale / (float)Math.Sqrt(MathF32.SumSq(p + i, d) * (1f / d) + eps2), d);
            }
        }

        /// <summary>Divides by the RMS of all the rows so far, which starts from a learned value.</summary>
        sealed class RunningNorm
        {
            readonly float scale, offset, frames, sum;

            public RunningNorm(ModelFile w, string k)
            {
                scale = w.Scalar(k + ".scale");
                offset = w.Scalar(k + ".offset");
                float rms = w.Scalar(k + ".ballast_rms");
                frames = 100f * Math.Abs(w.Scalar(k + ".ballast_frames"));
                sum = frames * rms * rms;
            }

            public void Apply(float[] x, int d)
            {
                float run = sum;
                fixed (float* p = x)
                    for (int t = 0; (t + 1) * d <= x.Length; t++)
                    {
                        run += MathF32.SumSq(p + t * d, d) * (1f / d);
                        MathF32.Scale(p + t * d, scale * (float)Math.Sqrt((frames + (t + 1)) / Math.Max(run, 1e-12f)) + offset, d);
                    }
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
                MathF32.Silu(h);
                AddAll(x, output.Apply(h, 0, t));
                Buffers.Return(h);
            }
        }

        /// <summary>o = the mean of the rows of x so far times the weights.</summary>
        static void RunningMean(float* o, float* x, float[] weights, int t)
        {
            int d = weights.Length;
            var sum = new float[d];
            fixed (float* s = sum, w = weights)
                for (int i = 0; i < t; i++, x += d, o += d)
                {
                    MathF32.Add(s, x, d);
                    float part = 1f / (i + 1);
                    for (int c = 0; c < d; c++) o[c] = s[c] * part * w[c];
                }
        }

        sealed class Convolution
        {
            readonly Linear input, output;
            readonly float[] weight, mean, none;        // weight: taps x dim
            readonly int dim, kernel;

            public Convolution(ModelFile w, string k, int dim, int kernel)
            {
                this.dim = dim;
                this.kernel = kernel;
                input = w.Linear(k + ".in_proj", true, 2 * dim, dim);
                weight = w.Transposed(k + ".depthwise_conv.weight", dim, kernel);
                mean = w.Vec(k + ".weighted_mean.weights", dim);
                output = w.Linear(k + ".out_proj", true, dim, dim);
                none = new float[dim];
            }

            public void AddTo(float[] x, int t)
            {
                int d = dim;
                var xs = Buffers.Rent(t * d);
                Buffer.BlockCopy(x, 0, xs, 0, t * d * 4);
                fixed (float* p = xs) MathF32.Scale(p, 3f, xs.Length);
                var z = input.Apply(xs, 0, t);
                for (int i = 0; i < t; i++) Buffer.BlockCopy(z, 2 * i * d * 4, xs, i * d * 4, d * 4);
                var y = Buffers.Rent(t * d);
                fixed (float* xp = xs, yp = y) RunningMean(yp, xp, mean, t);
                int parts = Math.Min(Work.Threads, t);
                Work.For(parts, part =>
                {
                    var tmp = new float[d];
                    fixed (float* xp = xs, yp = y, zp = z, wp = weight, np = none, a = tmp)
                        for (int i = t * part / parts; i < t * (part + 1) / parts; i++)
                        {
                            int first = Math.Max(0, kernel - 1 - i);
                            MathF32.Taps(a, np, wp + first * d, xp + (i + first - (kernel - 1)) * d, kernel - first, d);
                            MathF32.Add(a, yp + i * d, d);
                            MathF32.MulSigmoid(yp + i * d, a, zp + (2 * i + 1) * d, d);
                        }
                });
                Buffers.Return(xs);
                Buffers.Return(z);
                MathF32.Silu(y);
                AddAll(x, output.Apply(y, 0, t));
                Buffers.Return(y);
            }
        }

        sealed class Attention
        {
            readonly RmsNorm norm;
            readonly Linear input, valueInput, output;
            readonly float[] position, mean;
            readonly int heads, qd, pd, vd;

            public Attention(ModelFile w, string k, int dim, int heads, int qd, int pd, int vd)
            {
                this.heads = heads;
                this.qd = qd;
                this.pd = pd;
                this.vd = vd;
                norm = new RmsNorm(w, k + ".in_norm");
                input = w.Linear(k + ".qkp_in_proj", true, heads * (2 * qd + pd), dim);
                position = w.Vec(k + ".rel_pos.weight", heads * pd * 2 * Frequencies);
                valueInput = w.Linear(k + ".vg_in_proj", true, 3 * heads * vd, dim);
                mean = w.Vec(k + ".weighted_mean.weights", heads * vd);
                output = w.Linear(k + ".out_proj", true, dim, heads * vd);
            }

            /// <summary>
            /// x += attention: weights from `before`, values from x. basis: encodings of the relative positions
            /// -(t - 1) .. t - 1; chunk: frames of a chunk, 0 for no limit; leftChunks: how many chunks back a frame sees.
            /// </summary>
            public void AddTo(float[] x, float[] before, int t, Linear basis, int chunk, int leftChunks)
            {
                int h = heads, qdim = h * qd, vdim = h * vd, w = input.N, np = 2 * t - 1;
                var xq = Buffers.Rent(before.Length);
                Buffer.BlockCopy(before, 0, xq, 0, before.Length * 4);
                norm.Apply(xq, input.K);
                var y = input.Apply(xq, 0, t);
                Buffers.Return(xq);
                var p = basis.Apply(position, 0, h * pd);       // (heads x pd) x positions

                // the gated values and their mean so far
                var z = valueInput.Apply(x, 0, t);
                float[] v = Buffers.Rent(t * vdim), m = Buffers.Rent(t * vdim), o = Buffers.Rent(t * vdim);
                fixed (float* zp = z, vp = v, mp = m)
                {
                    for (int i = 0; i < t; i++) MathF32.MulSigmoid(vp + i * vdim, zp + 3 * i * vdim, zp + (3 * i + 1) * vdim, vdim);
                    RunningMean(mp, vp, mean, t);
                }

                float scale = 1f / (float)Math.Sqrt(qd);
                Work.For(h, hh =>
                {
                    var q = Buffers.Rent(t * qd);
                    for (int i = 0; i < t; i++)
                        for (int c = 0; c < qd; c++) q[i * qd + c] = y[i * w + hh * qd + c] * scale;
                    var keys = Linear.FromStridedRows(y, qdim + hh * qd, t, qd, w);
                    var a = keys.Apply(q, 0, t);
                    keys.Release();
                    Buffers.Return(q);
                    fixed (float* ap = a, pp = p)
                        for (int i = 0; i < t; i++)
                        {
                            float* row = ap + i * t;
                            for (int c = 0; c < pd; c++) MathF32.Axpy(row, y[i * w + 2 * qdim + hh * pd + c], pp + (hh * pd + c) * np + t - 1 - i, t);
                            if (chunk > 0)
                            {
                                int from = Math.Max(0, i / chunk - leftChunks) * chunk, to = Math.Min((i / chunk + 1) * chunk, t);
                                for (int j = 0; j < from; j++) row[j] = -1000f;
                                for (int j = to; j < t; j++) row[j] = -1000f;
                            }
                            MathF32.Softmax(row, t);
                        }
                    var values = Linear.FromStridedCols(v, hh * vd, t, vd, vdim);
                    var r = values.Apply(a, 0, t);
                    values.Release();
                    for (int i = 0; i < t; i++) Buffer.BlockCopy(r, i * vd * 4, o, (i * vdim + hh * vd) * 4, vd * 4);
                    Buffers.Return(a);
                    Buffers.Return(r);
                });
                fixed (float* zp = z, op = o, mp = m)
                    for (int i = 0; i < t; i++)
                    {
                        MathF32.Add(op + i * vdim, mp + i * vdim, vdim);
                        MathF32.MulSigmoid(op + i * vdim, op + i * vdim, zp + (3 * i + 2) * vdim, vdim);
                    }
                AddAll(x, output.Apply(o, 0, t));
                foreach (var b in new[] { y, p, z, v, m, o }) Buffers.Return(b);
            }
        }

        sealed class Layer
        {
            readonly FeedForward ff1, ff2;
            readonly Attention attention;
            readonly Convolution convolution;       // null: a layer without it and ff2
            readonly RunningNorm norm;
            readonly int dim;

            public Layer(ModelFile w, string p, int dim, int heads, int qd, int pd, int vd, int kernel)
            {
                this.dim = dim;
                ff1 = new FeedForward(w, p + ".feed_forward1", dim);
                attention = new Attention(w, p + ".self_attn", dim, heads, qd, pd, vd);
                if (kernel > 0)
                {
                    convolution = new Convolution(w, p + ".conv_module", dim, kernel);
                    ff2 = new FeedForward(w, p + ".feed_forward2", dim);
                }
                norm = new RunningNorm(w, p + ".norm");
            }

            public void Forward(float[] x, int t, Linear basis, int chunk, int leftChunks)
            {
                var before = Buffers.Rent(x.Length);
                Buffer.BlockCopy(x, 0, before, 0, x.Length * 4);
                ff1.AddTo(x, t);
                attention.AddTo(x, before, t, basis, chunk, leftChunks);
                if (convolution != null)
                {
                    convolution.AddTo(x, t);
                    ff2.AddTo(x, t);
                }
                for (int i = 0; i < x.Length; i++) x[i] = before[i] + 0.25f * (x[i] - before[i]);
                Buffers.Return(before);
                norm.Apply(x, dim);
                for (int i = 0; i < x.Length; i++)
                    if (x[i] > 5f) x[i] = 5f;
                    else if (x[i] < -5f) x[i] = -5f;
            }
        }

        /// <summary>Layers over ds frames at a time, which are taken as one wide row.</summary>
        sealed class Stack
        {
            public readonly int Down;
            readonly Linear input, output;          // output: the input matrix transposed
            readonly float scale;
            readonly float[] residual;
            readonly Layer[] layers;

            public Stack(ModelFile w, int s, int fullDim)
            {
                int dim = w.Setting("encoder_dim." + s, 4, 4096);
                Down = w.Setting("downsampling_factor." + s, 1, 64);
                int heads = w.Setting("num_heads." + s, 1, 64), qd = w.Setting("query_head_dim." + s, 1, 1024);
                int pd = w.Setting("pos_head_dim." + s, 1, 1024), vd = w.Setting("value_head_dim." + s, 1, 1024);
                int kernel = w.Setting("cnn_module_kernel." + s, 0, 255);
                string b = "encoder.encoders." + s;
                int wide = checked(fullDim * Down);
                input = w.Matrix(b + ".proj.weight", dim, wide, null);
                output = Linear.FromRows(w.Transposed(b + ".proj.weight", dim, wide), wide, dim);
                scale = w.Scalar(b + ".input_scale");
                layers = new Layer[w.Setting("num_encoder_layers." + s, 1, 64)];
                residual = w.Vec(b + ".residual_scales", layers.Length + 1);
                for (int l = 0; l < layers.Length; l++) layers[l] = new Layer(w, b + ".layers." + l, dim, heads, qd, pd, vd, kernel);
            }

            /// <summary>x: frames x fullDim, a multiple of Down frames, changed in place.</summary>
            public void Forward(float[] x, int frames, int chunk, int leftChunks)
            {
                int t = frames / Down;
                var y = input.Apply(x, 0, t);
                var sum = Buffers.RentZeros(y.Length);
                var basis = Linear.FromRows(Basis(t), 2 * t - 1, 2 * Frequencies);
                fixed (float* s = sum, p = y)
                {
                    MathF32.Axpy(s, residual[0], p, y.Length);
                    MathF32.Scale(p, scale, y.Length);
                    for (int l = 0; l < layers.Length; l++)
                    {
                        layers[l].Forward(y, t, basis, chunk / Down, leftChunks);
                        MathF32.Axpy(s, residual[l + 1], p, y.Length);
                    }
                }
                basis.Release();
                AddAll(x, output.Apply(sum, 0, t));
                Buffers.Return(y);
                Buffers.Return(sum);
            }
        }

        /// <summary>
        /// Encodings of the relative positions -(t - 1) .. t - 1: the Fourier transform of triangles around 64 frequencies,
        /// real parts, then imaginary ones.
        /// </summary>
        static float[] Basis(int t)
        {
            const int n = Frequencies;
            const double low = 0.001;
            double lo = Math.Log(low), hi = Math.Log(1 + low);
            var f = new double[n];
            for (int k = 1; k < n; k++) f[k] = Math.PI * (Math.Exp(lo + (hi - lo) * k / (n - 1)) - low);
            var o = new float[(2 * t - 1) * 2 * n];
            for (int k = 0; k < n; k++)
            {
                o[(t - 1) * 2 * n + k] = 1f;
                double wl = k == 0 ? f[1] - f[0] : f[k] - f[k - 1], wr = k + 1 == n ? f[n - 1] - f[n - 2] : f[k + 1] - f[k], size = 0.5 * (wl + wr);
                for (int d = 1; d < t; d++)
                {
                    double a = f[k] * d, r = (f[k] - wr) * d, l = (f[k] + wl) * d, d2 = (double)d * d;
                    float re = (float)(((Math.Cos(a) - Math.Cos(r)) / (wr * d2) + (Math.Cos(a) - Math.Cos(l)) / (wl * d2)) / size);
                    float im = (float)(((Math.Sin(a) - Math.Sin(r)) / (wr * d2) + (Math.Sin(a) - Math.Sin(l)) / (wl * d2)) / size);
                    int later = (t - 1 + d) * 2 * n + k, earlier = (t - 1 - d) * 2 * n + k;
                    o[later] = o[earlier] = re;
                    o[later + n] = im;
                    o[earlier + n] = -im;
                }
            }
            return o;
        }

        #endregion

        public Zapformer(ModelFile w) : base(w, new[] { 0, 3, 5 }, 16, 64, MathF32.Swash, MathF32.Swash)
        {
            outDown = w.Settings.ContainsKey("output_downsampling_factor") ? w.Setting("output_downsampling_factor", 1, 16) : 2;
            OutputDim = InputDim * outDown;
            stacks = new Stack[w.Setting("n_stacks", 1, 16)];
            longest = 1;
            for (int s = 0; s < stacks.Length; s++)
            {
                stacks[s] = new Stack(w, s, InputDim);
                longest = Math.Max(longest, stacks[s].Down);
            }
            if (longest % outDown != 0) throw new InvalidDataException("model file: bad downsampling");
            outNorm = new RmsNorm(w, "encoder.out_norm");
        }

        protected override float[] Run(float[] feats, int t, float[] language, out int te) => Run(feats, t, language, 0, 0, out te);

        /// <summary>chunk: frames at 50 Hz of a chunk, 0 for the full context; left: frames seen before the chunk.</summary>
        float[] Run(float[] feats, int t, float[] language, int chunk, int left, out int te)
        {
            var rows = Convolutions(feats, ref t, 3);
            var e = Embed(rows, t);
            // whole groups of the longest stack: the last frame is repeated
            int d = InputDim, full = (t + longest - 1) / longest * longest;
            var x = new float[full * d];
            Buffer.BlockCopy(e, 0, x, 0, t * d * 4);
            Buffers.Return(e);
            fixed (float* p = x) MathF32.Scale(p, 0.15f, t * d);
            for (int i = 0; i < t; i++) MathF32.Add(x, i * d, language, 0, d);
            for (int i = t; i < full; i++) Buffer.BlockCopy(x, (t - 1) * d * 4, x, i * d * 4, d * 4);

            foreach (var s in stacks)
            {
                Work.Cancellation.ThrowIfCancellationRequested();
                s.Forward(x, full, chunk, chunk > 0 ? left / chunk : 0);
            }

            te = (t + outDown - 1) / outDown;
            Array.Resize(ref x, te * OutputDim);
            outNorm.Apply(x, OutputDim);
            return x;
        }

        #region Stream

        public override EncoderStream Stream(int chunk, int left) => new Window(this, chunk, left);

        /// <summary>Keeps no state but the features: every chunk is encoded again with those it can look back at.</summary>
        sealed class Window : EncoderStream
        {
            readonly Zapformer encoder;
            readonly int chunk, left;
            float[] window = new float[0];

            public Window(Zapformer encoder, int chunk, int left)
            {
                this.encoder = encoder;
                this.chunk = chunk;
                this.left = left;
            }

            protected override float[] Run(float[] feats, float[] language, out int te)
            {
                int longest = (2 * (left + chunk) + 16) * Fbank.Bins;
                int fresh = window.Length == 0 ? feats.Length : 2 * chunk * Fbank.Bins;
                int keep = Math.Min(window.Length, Math.Max(0, longest - fresh));
                var all = new float[keep + fresh];
                Array.Copy(window, window.Length - keep, all, 0, keep);
                Array.Copy(feats, feats.Length - fresh, all, keep, fresh);
                window = all;
                int frames;
                var enc = encoder.Run(all, all.Length / Fbank.Bins, language, chunk, left, out frames);
                te = Math.Min(Math.Max(1, chunk / 2), frames);
                var last = new float[te * encoder.OutputDim];
                Array.Copy(enc, (frames - te) * encoder.OutputDim, last, 0, last.Length);
                return last;
            }
        }

        #endregion
    }
}
