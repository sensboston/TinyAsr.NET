using System;
using System.IO;

namespace TinyAsr
{
    /// <summary>
    /// The encoder: features to frames at 25 Hz. This part is the front end, common to both kinds: three convolutions, a
    /// ConvNeXt layer and a projection. Activations are row-major: frames x channels.
    /// </summary>
    internal abstract unsafe class Encoder
    {
        const int FW = 19;      // frequency width after the front-end convolutions
        const int C3 = 128;     // their output channels

        readonly int channels0, channels1;
        readonly Linear conv0, conv1, conv2, point1, point2, embedOut;
        readonly float[] depthW, depthB;
        readonly Action<float[]> afterConvolution, insideConvNext;

        /// <summary>Width of the first stack (what the language vector is added to) and of the output.</summary>
        public int InputDim { get; private set; }
        public int OutputDim { get; protected set; }

        public static Encoder Load(ModelFile w)
        {
            string arch;
            int zap;
            bool zapformer = (w.Text.TryGetValue("arch", out arch) && arch == "zapformer") || (w.Settings.TryGetValue("arch", out zap) && zap == 1);
            return zapformer ? (Encoder)new Zapformer(w) : new Zipformer(w);
        }

        /// <param name="w">The model.</param>
        /// <param name="numbers">The convolutions' numbers in the file.</param>
        /// <param name="c0">Channels after the first convolution.</param>
        /// <param name="c1">Channels after the second one.</param>
        /// <param name="afterConvolution">Activation after each convolution.</param>
        /// <param name="insideConvNext">Activation inside ConvNeXt.</param>
        protected Encoder(ModelFile w, int[] numbers, int c0, int c1, Action<float[]> afterConvolution, Action<float[]> insideConvNext)
        {
            this.afterConvolution = afterConvolution;
            this.insideConvNext = insideConvNext;
            channels0 = c0;
            channels1 = c1;
            InputDim = w.Setting("encoder_dim.0", 4, 4096);
            const string e = "encoder_embed.";
            conv0 = Conv3(w, e + "conv." + numbers[0], c0, 1);
            conv1 = Conv3(w, e + "conv." + numbers[1], c1, c0);
            conv2 = Conv3(w, e + "conv." + numbers[2], C3, c1);
            depthW = w.Transposed(e + "convnext.depthwise_conv.weight", C3, 49);
            depthB = w.Vec(e + "convnext.depthwise_conv.bias", C3);
            point1 = w.Linear(e + "convnext.pointwise_conv1", true, 0, C3);
            point2 = w.Linear(e + "convnext.pointwise_conv2", true, C3, point1.N);
            // the file's columns are (channel, frequency), the activations here (frequency, channel)
            embedOut = w.Matrix(e + "out.weight", InputDim, FW * C3, p => p % C3 * FW + p / C3, true);
            embedOut.Bias = w.Vec(e + "out.bias", InputDim);
        }

        /// <summary>A 3 x 3 convolution as a matrix over (tap, channel) columns.</summary>
        static Linear Conv3(ModelFile w, string k, int cout, int cin)
        {
            var l = w.Matrix(k + ".weight", cout, 9 * cin, p => p % cin * 9 + p / cin);
            l.Bias = w.Vec(k + ".bias", cout);
            return l;
        }

        /// <summary>Features (t x 80) of a whole segment to encoder frames (te x OutputDim).</summary>
        public float[] Encode(float[] feats, int t, float[] language, out int te)
        {
            Buffers.Current = new Buffers();
            try { return Run(feats, t, language, out te); }
            finally { Buffers.Current = null; }
        }

        protected abstract float[] Run(float[] feats, int t, float[] language, out int te);

        /// <summary>A recognition of sound as it arrives.</summary>
        /// <param name="chunk">Frames at 50 Hz per step.</param>
        /// <param name="left">Frames at 50 Hz a step can look back at.</param>
        public abstract EncoderStream Stream(int chunk, int left);

        #region Front end

        /// <summary>The convolutions: features to t rows, between `pad` rows of zeros.</summary>
        protected float[] Convolutions(float[] feats, ref int t, int pad)
        {
            int f = Fbank.Bins;
            var x = Convolve(feats, ref t, ref f, 1, conv0, 1, 1, 1, 0);
            x = Convolve(x, ref t, ref f, channels0, conv1, 2, 2, 0, 0);
            x = Convolve(x, ref t, ref f, channels1, conv2, 1, 2, 0, pad);
            if (f != FW) throw new InvalidDataException("model file: unexpected front end");
            return x;
        }

        /// <summary>ConvNeXt and the projection; rows has 3 rows of context before and after the t wanted.</summary>
        protected float[] Embed(float[] rows, int t) => embedOut.Apply(ConvNext(rows, t), 0, t);

        protected const int EmbedRow = FW * C3;

        /// <summary>
        /// 3 x 3 convolution and activation over a channels-last image t x f x cin; pf: frequency padding, pad: rows of
        /// zeros around the output.
        /// </summary>
        float[] Convolve(float[] x, ref int t, ref int f, int cin, Linear l, int st, int sf, int pf, int pad)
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
                afterConvolution(r);
                Buffer.BlockCopy(r, 0, y, (pad + i0) * fo * n * 4, r.Length * 4);
                Buffers.Return(col);
                Buffers.Return(r);
            });
            t = to;
            f = fo;
            return y;
        }

        float[] ConvNext(float[] rows, int t)
        {
            const int row = EmbedRow, block = 4;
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
                insideConvNext(h);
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

        #region Shared steps

        /// <summary>x += y; y is not used afterwards.</summary>
        protected static void AddAll(float[] x, float[] y)
        {
            MathF32.Add(x, 0, y, 0, y.Length);
            Buffers.Return(y);
        }

        #endregion
    }

    /// <summary>What an encoder keeps between the chunks of a stream.</summary>
    internal abstract class EncoderStream
    {
        /// <summary>Encoder frames of the next chunk; feats: 2 * chunk + 13 feature frames, 13 of them shared with the chunk before.</summary>
        public float[] Next(float[] feats, float[] language, out int te)
        {
            Buffers.Current = new Buffers();
            try { return Run(feats, language, out te); }
            finally { Buffers.Current = null; }
        }

        protected abstract float[] Run(float[] feats, float[] language, out int te);
    }
}
