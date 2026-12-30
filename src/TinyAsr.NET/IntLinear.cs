#if NET8_0_OR_GREATER
using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TinyAsr
{
    /// <summary>
    /// The product on 8-bit integers (AVX2, AVX-VNNI): the activations of every row and group are rounded to -127..127 with a
    /// scale of their own, the sums over a group are exact integers. The same arithmetic as the original's integer
    /// kernels, so the same results.
    ///
    /// Weights: panels of 8 outputs. 32 bytes hold four consecutive k of each output; for int4 the high nibbles hold
    /// the next four. int4 codes are stored plus 8 (0..15).
    /// </summary>
    internal sealed unsafe partial class Linear
    {
        const int IR = 8;
        const int RowBlock = 64;

        byte[] codes;           // null: not an integer matrix
        float[] codeScales;     // panels x groups x 8
        float[] paddedBias;

        public static bool IntegerSupported => Avx2.IsSupported;

#if NET10_0_OR_GREATER
        static bool Vnni => AvxVnni.IsSupported;
#else
        static bool Vnni => false;      // a preview feature before .NET 10
#endif

        static Linear IntegerFromCodes(int n, int k, int group, bool int4, Func<int, int, sbyte> code, Func<int, int, float> scale)
        {
            int np = (n + IR - 1) / IR, ng = k / group, bytes = int4 ? k * IR / 2 : k * IR;
            var r = new Linear(n, k) { group = group, int4 = int4, codes = new byte[np * bytes], codeScales = new float[np * ng * IR] };
            if (int4) r.codes.AsSpan().Fill(0x88);
            for (int j = 0; j < n; j++)
            {
                int at = j / IR * bytes, l = j % IR;
                for (int p = 0; p < k; p++)
                {
                    int v = code(j, p);
                    if (int4)
                    {
                        ref byte b = ref r.codes[at + p / 8 * 32 + l * 4 + p % 4];
                        b = (byte)(p % 8 < 4 ? (b & 0xf0) | (v + 8) : (b & 0x0f) | (v + 8) << 4);
                    }
                    else r.codes[at + p / 4 * 32 + l * 4 + p % 4] = (byte)v;
                }
                for (int c = 0; c < ng; c++) r.codeScales[(j / IR * ng + c) * IR + l] = scale(j, c);
            }
            return r;
        }

        /// <summary>Rounded activations: codes, and per row and group the scale and the sum of the codes.</summary>
        static void Quantize(float* x, int groups, int group, sbyte* q, float* s, int* sum)
        {
            var sign = Vector256.Create(-0f);
            var half = Vector256.Create(0.5f);
            for (int i = 0; i < groups; i++, x += group, q += group)
            {
                var m = Vector256<float>.Zero;
                for (int j = 0; j < group; j += 8) m = Avx.Max(Avx.AndNot(sign, Avx.LoadVector256(x + j)), m);
                var m4 = Sse.Max(m.GetLower(), m.GetUpper());
                m4 = Sse.Max(m4, Sse.MoveHighToLow(m4, m4));
                float max = Sse.MaxScalar(m4, Sse.Shuffle(m4, m4, 1)).ToScalar();
                var inv = Vector256.Create(max > 0f ? 127f / max : 0f);
                var total = Vector256<int>.Zero;
                for (int j = 0; j < group; j += 16)
                {
                    // half away from zero
                    var a = Avx.Multiply(Avx.LoadVector256(x + j), inv);
                    var b = Avx.Multiply(Avx.LoadVector256(x + j + 8), inv);
                    var ia = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(a, Avx.Or(half, Avx.And(a, sign))));
                    var ib = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(b, Avx.Or(half, Avx.And(b, sign))));
                    total = Avx2.Add(total, Avx2.Add(ia, ib));
                    // packing works within 128-bit halves: a0 b0 a1 b1 in quarters, put in order as 16-bit values
                    var w = Avx2.Permute4x64(Avx2.PackSignedSaturate(ia, ib).AsInt64(), 0xd8).AsInt16();
                    Sse2.Store(q + j, Sse2.PackSignedSaturate(w.GetLower(), w.GetUpper()));
                }
                s[i] = max / 127f;
                sum[i] = Vector256.Sum(total);
            }
        }

        float[] ApplyInteger(float[] x, int xo, int m)
        {
            int ng = K / group, np = (N + IR - 1) / IR;
            var init = paddedBias;
            if (init == null)
            {
                init = new float[np * IR];
                if (Bias != null) Array.Copy(Bias, init, N);
                paddedBias = init;
            }
            var o = Buffers.Rent(m * N);
            // the codes: a float array serves as the bytes
            var qa = Buffers.Rent((m * K + 3) / 4);
            var sa = Buffers.Rent(m * ng);
            var za = new int[m * ng];
            fixed (float* xp = x, op = o, s = sa, b = init)
            fixed (float* qf = qa)
            fixed (int* z = za)
            {
                float* a = xp + xo, r = op, s1 = s, b1 = b;
                sbyte* q = (sbyte*)qf, q1 = q;
                int* z1 = z;
                bool split = Work.Threads > 1 && (long)m * N * K >= Work.MinWork;
                if (split && m >= 16)
                {
                    int parts = Math.Min(m, Work.Threads);
                    Work.For(parts, i =>
                    {
                        int from = m * i / parts, to = m * (i + 1) / parts;
                        Quantize(a + (long)from * K, (to - from) * ng, group, q1 + (long)from * K, s1 + from * ng, z1 + from * ng);
                    });
                }
                else Quantize(a, m * ng, group, q, s, z);
                int tasks = split ? Math.Min(np, Work.Threads * 2) : 1;
                Work.For(tasks, i => MultiplyInteger(q1, s1, z1, m, b1, r, (int)((long)np * i / tasks), (int)((long)np * (i + 1) / tasks)));
            }
            Buffers.Return(qa);
            Buffers.Return(sa);
            return o;
        }

        void MultiplyInteger(sbyte* q, float* s, int* z, int m, float* init, float* o, int p0, int p1)
        {
            int ng = K / group, bytes = int4 ? K * IR / 2 : K * IR;
            int offset = int4 ? 8 : Vnni ? 128 : 0;      // what the kernels add to every code
            float* tile = stackalloc float[IR * 4];
            fixed (byte* w = codes)
            fixed (float* ws = codeScales)
                for (int r0 = 0; r0 < m; r0 += RowBlock)
                    for (int jp = p0; jp < p1; jp++)
                    {
                        int end = Math.Min(m, r0 + RowBlock), cols = Math.Min(IR, N - jp * IR);
                        for (int i = r0; i < end; i += 4)
                        {
                            // fewer than four rows: the last one is repeated, its extra results are dropped
                            int rows = Math.Min(4, end - i), i1 = i + Math.Min(1, rows - 1), i2 = i + Math.Min(2, rows - 1), i3 = i + rows - 1;
                            bool whole = rows == 4 && cols == IR;
                            float* d = whole ? o + (long)i * N + jp * IR : tile;
                            int stride = whole ? N : IR;
                            byte* wp = w + (long)jp * bytes;
                            float* sp = ws + jp * ng * IR;
                            var f0 = Vector256<float>.Zero;
                            Vector256<float> f1 = f0, f2 = f0, f3 = f0;
                            for (int c = 0; c < ng; c++)
                            {
                                int at = c * group, g0 = i * ng + c, g1 = i1 * ng + c, g2 = i2 * ng + c, g3 = i3 * ng + c;
                                Vector256<int> d0, d1, d2, d3;
                                sbyte* a0 = q + (long)i * K + at, a1 = q + (long)i1 * K + at, a2 = q + (long)i2 * K + at, a3 = q + (long)i3 * K + at;
                                if (int4)
                                {
                                    if (Vnni) Sums4Vnni(wp + at * 4, a0, a1, a2, a3, group, out d0, out d1, out d2, out d3);
                                    else Sums4(wp + at * 4, a0, a1, a2, a3, group, out d0, out d1, out d2, out d3);
                                }
                                else if (Vnni) Sums8Vnni(wp + at * 8, a0, a1, a2, a3, group, out d0, out d1, out d2, out d3);
                                else Sums8(wp + at * 8, a0, a1, a2, a3, group, out d0, out d1, out d2, out d3);
                                if (offset != 0)
                                {
                                    d0 = Avx2.Subtract(d0, Vector256.Create(offset * z[g0]));
                                    d1 = Avx2.Subtract(d1, Vector256.Create(offset * z[g1]));
                                    d2 = Avx2.Subtract(d2, Vector256.Create(offset * z[g2]));
                                    d3 = Avx2.Subtract(d3, Vector256.Create(offset * z[g3]));
                                }
                                var sw = Avx.LoadVector256(sp + c * IR);
                                f0 = Avx.Add(f0, Avx.Multiply(Avx.ConvertToVector256Single(d0), Avx.Multiply(Vector256.Create(s[g0]), sw)));
                                f1 = Avx.Add(f1, Avx.Multiply(Avx.ConvertToVector256Single(d1), Avx.Multiply(Vector256.Create(s[g1]), sw)));
                                f2 = Avx.Add(f2, Avx.Multiply(Avx.ConvertToVector256Single(d2), Avx.Multiply(Vector256.Create(s[g2]), sw)));
                                f3 = Avx.Add(f3, Avx.Multiply(Avx.ConvertToVector256Single(d3), Avx.Multiply(Vector256.Create(s[g3]), sw)));
                            }
                            var b = Avx.LoadVector256(init + jp * IR);
                            Avx.Store(d, Avx.Add(f0, b));
                            Avx.Store(d + stride, Avx.Add(f1, b));
                            Avx.Store(d + 2 * stride, Avx.Add(f2, b));
                            Avx.Store(d + 3 * stride, Avx.Add(f3, b));
                            if (!whole)
                                for (int h = 0; h < rows; h++)
                                    for (int l = 0; l < cols; l++) o[(long)(i + h) * N + jp * IR + l] = tile[h * IR + l];
                        }
                    }
        }

        /// <summary>Sums of (code + 8) * activation over a group, for 8 outputs and four rows.</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Sums4(byte* w, sbyte* a0, sbyte* a1, sbyte* a2, sbyte* a3, int group,
            out Vector256<int> r0, out Vector256<int> r1, out Vector256<int> r2, out Vector256<int> r3)
        {
            var low = Vector256.Create((byte)15);
            var ones = Vector256.Create((short)1);
            Vector256<int> d0 = Vector256<int>.Zero, d1 = d0, d2 = d0, d3 = d0;
            for (int p = 0; p < group;)
            {
                // 16-bit sums hold 8 products of pairs: 8 * 2 * 15 * 127 < 2^15
                int end = Math.Min(group, p + 32);
                Vector256<short> s0 = Vector256<short>.Zero, s1 = s0, s2 = s0, s3 = s0;
                for (; p < end; p += 8, w += 32)
                {
                    var v = Avx.LoadVector256(w);
                    var lo = Avx2.And(v, low);
                    s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(lo, Four(a0 + p)));
                    s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(lo, Four(a1 + p)));
                    s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(lo, Four(a2 + p)));
                    s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(lo, Four(a3 + p)));
                    var hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), low);
                    s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(hi, Four(a0 + p + 4)));
                    s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(hi, Four(a1 + p + 4)));
                    s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(hi, Four(a2 + p + 4)));
                    s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(hi, Four(a3 + p + 4)));
                }
                d0 = Avx2.Add(d0, Avx2.MultiplyAddAdjacent(s0, ones));
                d1 = Avx2.Add(d1, Avx2.MultiplyAddAdjacent(s1, ones));
                d2 = Avx2.Add(d2, Avx2.MultiplyAddAdjacent(s2, ones));
                d3 = Avx2.Add(d3, Avx2.MultiplyAddAdjacent(s3, ones));
            }
            r0 = d0;
            r1 = d1;
            r2 = d2;
            r3 = d3;
        }

        /// <summary>Sums of code * activation over a group, for 8 outputs and four rows.</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Sums8(byte* w, sbyte* a0, sbyte* a1, sbyte* a2, sbyte* a3, int group,
            out Vector256<int> r0, out Vector256<int> r1, out Vector256<int> r2, out Vector256<int> r3)
        {
            var ones = Vector256.Create((short)1);
            Vector256<int> d0 = Vector256<int>.Zero, d1 = d0, d2 = d0, d3 = d0;
            for (int p = 0; p < group; p += 4, w += 32)
            {
                // |code| times the activation with the sign of the code: a pair fits 16 bits
                var v = Avx.LoadVector256((sbyte*)w);
                var u = Avx2.Abs(v);
                d0 = Avx2.Add(d0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx2.Sign(Four(a0 + p), v)), ones));
                d1 = Avx2.Add(d1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx2.Sign(Four(a1 + p), v)), ones));
                d2 = Avx2.Add(d2, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx2.Sign(Four(a2 + p), v)), ones));
                d3 = Avx2.Add(d3, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(u, Avx2.Sign(Four(a3 + p), v)), ones));
            }
            r0 = d0;
            r1 = d1;
            r2 = d2;
            r3 = d3;
        }

        /// <summary>The sums of Sums4 with one instruction per product (AVX-VNNI).</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Sums4Vnni(byte* w, sbyte* a0, sbyte* a1, sbyte* a2, sbyte* a3, int group,
            out Vector256<int> r0, out Vector256<int> r1, out Vector256<int> r2, out Vector256<int> r3)
        {
            var low = Vector256.Create((byte)15);
            Vector256<int> d0 = Vector256<int>.Zero, d1 = d0, d2 = d0, d3 = d0;
            for (int p = 0; p < group; p += 8, w += 32)
            {
                var v = Avx.LoadVector256(w);
                var lo = Avx2.And(v, low);
                d0 = Add4(d0, lo, Four(a0 + p));
                d1 = Add4(d1, lo, Four(a1 + p));
                d2 = Add4(d2, lo, Four(a2 + p));
                d3 = Add4(d3, lo, Four(a3 + p));
                var hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), low);
                d0 = Add4(d0, hi, Four(a0 + p + 4));
                d1 = Add4(d1, hi, Four(a1 + p + 4));
                d2 = Add4(d2, hi, Four(a2 + p + 4));
                d3 = Add4(d3, hi, Four(a3 + p + 4));
            }
            r0 = d0;
            r1 = d1;
            r2 = d2;
            r3 = d3;
        }

        /// <summary>Sums of (code + 128) * activation over a group, for 8 outputs and four rows (AVX-VNNI).</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Sums8Vnni(byte* w, sbyte* a0, sbyte* a1, sbyte* a2, sbyte* a3, int group,
            out Vector256<int> r0, out Vector256<int> r1, out Vector256<int> r2, out Vector256<int> r3)
        {
            var flip = Vector256.Create((byte)0x80);
            Vector256<int> d0 = Vector256<int>.Zero, d1 = d0, d2 = d0, d3 = d0;
            for (int p = 0; p < group; p += 4, w += 32)
            {
                var u = Avx2.Xor(Avx.LoadVector256(w), flip);
                d0 = Add4(d0, u, Four(a0 + p));
                d1 = Add4(d1, u, Four(a1 + p));
                d2 = Add4(d2, u, Four(a2 + p));
                d3 = Add4(d3, u, Four(a3 + p));
            }
            r0 = d0;
            r1 = d1;
            r2 = d2;
            r3 = d3;
        }

        /// <summary>sum + the products of four neighbours each.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<int> Add4(Vector256<int> sum, Vector256<byte> u, Vector256<sbyte> a)
        {
#if NET10_0_OR_GREATER
            return AvxVnni.MultiplyWideningAndAdd(sum, u, a);
#else
            throw new PlatformNotSupportedException();
#endif
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<sbyte> Four(sbyte* a) => Avx2.BroadcastScalarToVector256((int*)a).AsSByte();
    }
}
#endif
