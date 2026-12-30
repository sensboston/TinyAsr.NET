using System;
using Xunit;

namespace TinyAsr.Tests
{
    public class KernelTests
    {
        const float Tolerance = 1e-5f;

        static void Fill(Random r, float[] x)
        {
            for (int i = 0; i < x.Length; i++) x[i] = (float)(r.NextDouble() * 2 - 1) * (i % 7 == 0 ? 5f : 0.3f);
        }

        /// <summary>Every shape at the edges of the kernels, one and several threads, against plain loops.</summary>
        [Theory]
        [InlineData(true, 64)]
        [InlineData(true, 16)]
        [InlineData(false, 64)]
        [InlineData(false, 192)]
        public void ProductsMatchPlainLoops(bool int4, int group)
        {
            var r = new Random(1);
            foreach (int k in new[] { group, group * 3 })
                foreach (int n in new[] { 1, 7, 8, 9, 16, 31, 130 })
                    foreach (int m in new[] { 1, 2, 3, 4, 5, 6, 7, 13, 65, 130 })
                    {
                        var codes = new sbyte[n * k];
                        for (int i = 0; i < codes.Length; i++) codes[i] = (sbyte)(int4 ? r.Next(-8, 8) : r.Next(-127, 128));
                        int ng = k / group;
                        float[] scales = new float[n * ng], bias = new float[n], x = new float[3 + m * k];
                        Fill(r, scales);
                        Fill(r, bias);
                        Fill(r, x);
                        for (int i = 0; i < group; i++) x[3 + i] = 0f;       // a group of zeros
                        foreach (bool integer in new[] { false, true })
                        {
                            var l = Linear.FromCodes(n, k, group, int4, integer, (j, p) => codes[j * k + p], (j, c) => scales[j * ng + c]);
                            l.Bias = bias;
                            var expected = l.IsInteger ? Rounded(x, 3, m, n, k, group, codes, scales, bias) : Plain(x, 3, m, n, k, group, codes, scales, bias);
                            foreach (int threads in new[] { 1, 4 })
                            {
                                Work.Threads = threads;
                                var o = l.Apply(x, 3, m);
                                Work.Threads = 1;
                                Assert.Equal(expected.Length, o.Length);
                                // integer sums are exact and the float steps the same: the same bits
                                for (int i = 0; i < o.Length; i++)
                                    if (l.IsInteger) Assert.Equal(expected[i], o[i]);
                                    else Assert.InRange(o[i] - expected[i], -Tolerance * k * (int4 ? 8 : 127), Tolerance * k * (int4 ? 8 : 127));
                            }
                        }
                    }
        }

        static float[] Plain(float[] x, int xo, int m, int n, int k, int group, sbyte[] codes, float[] scales, float[] bias)
        {
            var o = new float[m * n];
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    double s = bias[j];
                    for (int p = 0; p < k; p++) s += (double)x[xo + i * k + p] * codes[j * k + p] * scales[j * (k / group) + p / group];
                    o[i * n + j] = (float)s;
                }
            return o;
        }

        /// <summary>The integer product as the original defines it (tile_scalar).</summary>
        static float[] Rounded(float[] x, int xo, int m, int n, int k, int group, sbyte[] codes, float[] scales, float[] bias)
        {
            int ng = k / group;
            var o = new float[m * n];
            var q = new int[k];
            var sa = new float[ng];
            for (int i = 0; i < m; i++)
            {
                for (int c = 0; c < ng; c++)
                {
                    float max = 0f;
                    for (int p = 0; p < group; p++) max = Math.Max(max, Math.Abs(x[xo + i * k + c * group + p]));
                    float inv = max > 0f ? 127f / max : 0f;
                    for (int p = 0; p < group; p++)
                    {
                        float v = x[xo + i * k + c * group + p] * inv;
                        q[c * group + p] = (int)(v + (v < 0f ? -0.5f : 0.5f));
                    }
                    sa[c] = max / 127f;
                }
                for (int j = 0; j < n; j++)
                {
                    float f = 0f;
                    for (int c = 0; c < ng; c++)
                    {
                        int d = 0;
                        for (int p = c * group; p < (c + 1) * group; p++) d += q[p] * codes[j * k + p];
                        float s = sa[c] * scales[j * ng + c];
                        float t = d * s;
                        f += t;
                    }
                    o[i * n + j] = f + bias[j];
                }
            }
            return o;
        }
    }
}
