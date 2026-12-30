using System;

namespace TinyAsr
{
    /// <summary>
    /// Kaldi log-mel filterbank: 25 ms Povey window every 10 ms, DC offset removed, pre-emphasis 0.97, 512-point power
    /// spectrum, 80 mel bins between 20 and 7600 Hz, no dither, mirrored edges (snip_edges = false).
    /// </summary>
    internal static class Fbank
    {
        public const int Bins = 80;
        const int Len = 400, Shift = 160, Fft = 512, Half = Fft / 2;

        static readonly float[] window = new float[Len];
        static readonly int[] first = new int[Bins];
        static readonly float[][] mel = new float[Bins][];
        static readonly float[] cos = new float[Half], sin = new float[Half];

        static Fbank()
        {
            for (int i = 0; i < Len; i++) window[i] = (float)Math.Pow(0.5 - 0.5 * Math.Cos(2 * Math.PI * i / (Len - 1)), 0.85);
            double lo = MelScale(20), hi = MelScale(7600), delta = (hi - lo) / (Bins + 1);
            for (int b = 0; b < Bins; b++)
            {
                double l = lo + b * delta, c = lo + (b + 1) * delta, r = lo + (b + 2) * delta;
                var w = new System.Collections.Generic.List<float>();
                for (int i = 0; i < Half; i++)
                {
                    double m = MelScale(i * 16000.0 / Fft);
                    if (m <= l || m >= r) continue;
                    if (w.Count == 0) first[b] = i;
                    w.Add((float)(m <= c ? (m - l) / (c - l) : (r - m) / (r - c)));
                }
                mel[b] = w.ToArray();
            }
            for (int k = 0; k < Half; k++)
            {
                cos[k] = (float)Math.Cos(-2 * Math.PI * k / Fft);
                sin[k] = (float)Math.Sin(-2 * Math.PI * k / Fft);
            }
        }

        static double MelScale(double f) => 1127.0 * Math.Log(1 + f / 700.0);

        public static int NumFrames(int samples) => (samples + Shift / 2) / Shift;

        /// <summary>Frames of the first n samples of a stream that no later sample can change.</summary>
        public static int NumReady(int n) => n < Len - Len / 2 + Shift / 2 ? 0 : (n - (Len - Len / 2 + Shift / 2)) / Shift + 1;

        /// <summary>The first sample that frame i reads.</summary>
        public static int FirstSample(int i) => Math.Max(0, i * Shift + Shift / 2 - Len / 2);

        /// <summary>The first t frames of x, 80 values each.</summary>
        public static float[] Compute(float[] x, int t) => Compute(x, x.Length, 0, 0, t);

        /// <summary>Frames from .. from + t - 1 of a stream of which x holds n samples, the first one being its sample `offset`.</summary>
        public static float[] Compute(float[] x, int n, int offset, int from, int t)
        {
            var o = new float[t * Bins];
            int blocks = (t + 63) / 64;
            Work.For(blocks, b =>
            {
                float[] w = new float[Len], re = new float[Half], im = new float[Half], pow = new float[Half];
                for (int i = b * 64; i < Math.Min(t, b * 64 + 64); i++) Frame(x, offset + n, offset, from + i, o, i * Bins, w, re, im, pow);
            });
            return o;
        }

        static void Frame(float[] x, int n, int offset, int i, float[] o, int at, float[] w, float[] re, float[] im, float[] pow)
        {
            int start = i * Shift + Shift / 2 - Len / 2;
            for (int j = 0; j < Len; j++)
            {
                int s = start + j;
                while (s < 0 || s >= n) s = s < 0 ? -s - 1 : 2 * n - 1 - s;
                w[j] = x[s - offset];
            }
            float mean = 0f;
            for (int j = 0; j < Len; j++) mean += w[j];
            mean /= Len;
            for (int j = 0; j < Len; j++) w[j] -= mean;
            for (int j = Len - 1; j > 0; j--) w[j] -= 0.97f * w[j - 1];
            w[0] -= 0.97f * w[0];

            // a real 512-point FFT through a complex 256-point one: even samples in re, odd ones in im
            Array.Clear(re, 0, Half);
            Array.Clear(im, 0, Half);
            for (int k = 0; k < Len / 2; k++)
            {
                re[k] = w[2 * k] * window[2 * k];
                im[k] = w[2 * k + 1] * window[2 * k + 1];
            }
            Transform(re, im);
            float x0 = re[0] + im[0];
            pow[0] = x0 * x0;
            for (int k = 1; k < Half / 2; k++)
            {
                int nk = Half - k;
                float er = 0.5f * (re[k] + re[nk]), ei = 0.5f * (im[k] - im[nk]);
                float or = 0.5f * (im[k] + im[nk]), oi = 0.5f * (re[nk] - re[k]);
                float tr = or * cos[k] - oi * sin[k], ti = or * sin[k] + oi * cos[k];
                pow[k] = (er + tr) * (er + tr) + (ei + ti) * (ei + ti);
                pow[nk] = (er - tr) * (er - tr) + (ti - ei) * (ti - ei);
            }
            int q = Half / 2;
            pow[q] = re[q] * re[q] + im[q] * im[q];
            for (int b = 0; b < Bins; b++)
            {
                float e = 0f;
                var m = mel[b];
                for (int k = 0; k < m.Length; k++) e += m[k] * pow[first[b] + k];
                o[at + b] = (float)Math.Log(Math.Max(e, 1.1920929e-7f));
            }
        }

        static void Transform(float[] re, float[] im)
        {
            for (int i = 1, j = 0; i < Half; i++)
            {
                int bit = Half >> 1;
                for (; (j & bit) != 0; bit >>= 1) j ^= bit;
                j |= bit;
                if (i >= j) continue;
                float r = re[i], m = im[i];
                re[i] = re[j];
                im[i] = im[j];
                re[j] = r;
                im[j] = m;
            }
            for (int len = 2; len <= Half; len <<= 1)
            {
                int step = Fft / len, h = len / 2;
                for (int s = 0; s < Half; s += len)
                    for (int k = 0; k < h; k++)
                    {
                        float c = cos[k * step], d = sin[k * step];
                        int a = s + k, b = a + h;
                        float xr = re[b] * c - im[b] * d, xi = re[b] * d + im[b] * c;
                        re[b] = re[a] - xr;
                        im[b] = im[a] - xi;
                        re[a] += xr;
                        im[a] += xi;
                    }
            }
        }
    }
}
