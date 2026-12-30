using System;
using System.Numerics;
using System.Runtime.CompilerServices;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Wasm;
using System.Runtime.Intrinsics.X86;
using Vec = System.Numerics.Vector<float>;
using Four = System.Runtime.Intrinsics.Vector128<float>;
#elif TINYASR_VECTOR_T
using Vec = System.Numerics.Vector<float>;
using Four = System.Numerics.Vector4;
#else
// Vector<T> is a separate package on .NET Framework; Vector4 is built in and the JIT maps it to SSE
using Vec = System.Numerics.Vector4;
using Four = System.Numerics.Vector4;
#endif

namespace TinyAsr
{
    /// <summary>Scalar and vector math shared by the encoder and the decoder.</summary>
    internal static unsafe class MathF32
    {
        static readonly int W = sizeof(Vec) / 4;

        #region Scalar functions

        /// <summary>exp via 2^i * 2^f with a degree-5 polynomial (relative error about 2e-7).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Exp(float x)
        {
            float t = x * 1.44269504f;
            if (t < -126f) t = -126f;
            else if (t > 126f) t = 126f;
            int i = (int)t;
            if (t < i) i--;
            float f = t - i;
            float p = 1f + f * (0.6931472f + f * (0.2402265f + f * (0.05550411f + f * (0.009618129f + f * 0.001333355f))));
            int bits = (i + 127) << 23;
            return *(float*)&bits * p;
        }

        /// <summary>ln for normal x > 0.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Ln(float x)
        {
            int b = *(int*)&x;
            int e = (b - 0x3f3504f3) >> 23;
            int mb = b - (e << 23);
            float m = *(float*)&mb;
            float s = (m - 1f) / (m + 1f);
            float z = s * s;
            float p = 2f + z * (0.6666667f + z * (0.4f + z * (0.2857143f + z * (0.2222222f + z * 0.1818182f))));
            return e * 0.693147181f + s * p;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Sigmoid(float x) => 1f / (1f + Exp(-x));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Tanh(float x) => 1f - 2f / (Exp(2f * x) + 1f);

        public static float Max(float[] v, int from, int n)
        {
            float m = float.MinValue;
            for (int i = from; i < from + n; i++) if (v[i] > m) m = v[i];
            return m;
        }

        /// <summary>log(sum(e^v)) of n values with maximum m.</summary>
        public static float LogSumExp(float[] v, int from, int n, float m)
        {
            float s = 0f;
            int i = 0;
            fixed (float* p = v)
            {
                float* x = p + from;
#if NET8_0_OR_GREATER
                if (Avx2.IsSupported && Fma.IsSupported)
                {
                    var sum = Vector256<float>.Zero;
                    for (; i + 8 <= n; i += 8) sum = Avx.Add(sum, Exp8(Avx.Subtract(Avx.LoadVector256(x + i), Vector256.Create(m))));
                    s = Vector256.Sum(sum);
                }
                else
                {
                    var sum = Vector128<float>.Zero;
                    for (; i + 4 <= n; i += 4) sum += Exp4(Vector128.Load(x + i) - Vector128.Create(m));
                    s = Vector128.Sum(sum);
                }
#else
                float* t = stackalloc float[Block];
                var total = Vector4.Zero;
                for (int l; (l = Math.Min(Block, (n - i) & ~3)) > 0; i += l)
                {
                    for (int j = 0; j < l; j += 4) *(Vector4*)(t + j) = *(Vector4*)(x + i + j) - new Vector4(m);
                    ExpBlock(t, l);
                    for (int j = 0; j < l; j += 4) total += *(Vector4*)(t + j);
                }
                s = total.X + total.Y + total.Z + total.W;
#endif
                for (; i < n; i++) s += Exp(x[i] - m);
            }
            return m + (float)Math.Log(s);
        }

        #endregion

        #region Activations

#if !NET8_0_OR_GREATER
        const int Block = 64;

        /// <summary>
        /// x = e^x for n values, a multiple of 4 up to Block. There are no integer vectors here, so the exponents are
        /// split off by scalar code in a pass of its own.
        /// </summary>
        static void ExpBlock(float* x, int n)
        {
            int* power = stackalloc int[Block];
            Vector4 lo = new Vector4(-126f), hi = new Vector4(126f), k = new Vector4(1.44269504f);
            for (int i = 0; i < n; i += 4) *(Vector4*)(x + i) = Vector4.Min(Vector4.Max(*(Vector4*)(x + i) * k, lo), hi);
            for (int i = 0; i < n; i++)
            {
                float t = x[i];
                int e = (int)(t + 127f);        // t + 127 > 0: rounds down
                if (e - 127 > t) e--;
                x[i] = t - (e - 127);
                power[i] = e << 23;
            }
            Vector4 c1 = new Vector4(0.6931472f), c2 = new Vector4(0.2402265f), c3 = new Vector4(0.05550411f);
            Vector4 c4 = new Vector4(0.009618129f), c5 = new Vector4(0.001333355f), one = Vector4.One;
            for (int i = 0; i < n; i += 4)
            {
                var f = *(Vector4*)(x + i);
                *(Vector4*)(x + i) = (one + f * (c1 + f * (c2 + f * (c3 + f * (c4 + f * c5))))) * *(Vector4*)(power + i);
            }
        }

        static void SwooshBlock(float* x, int n, float shift, float c)
        {
            float* e = stackalloc float[Block], u = stackalloc float[Block], ln2 = stackalloc float[Block];
            Vector4 sh = new Vector4(shift), one = Vector4.One;
            for (int i = 0; i < n; i += 4)
            {
                var v = *(Vector4*)(x + i) - sh;
                *(Vector4*)(u + i) = Vector4.Max(v, Vector4.Zero);
                *(Vector4*)(e + i) = Vector4.Min(v, Vector4.Zero - v);
            }
            ExpBlock(e, n);
            // ln(1 + e): the argument is in 1..2, so its exponent is 0 or, after halving, 1
            for (int i = 0; i < n; i++)
            {
                float m = 1f + e[i];
                bool big = m >= 1.41421354f;
                e[i] = big ? m * 0.5f : m;
                ln2[i] = big ? 0.693147181f : 0f;
            }
            Vector4 p0 = new Vector4(2f), p1 = new Vector4(0.6666667f), p2 = new Vector4(0.4f), p3 = new Vector4(0.2857143f);
            Vector4 p4 = new Vector4(0.2222222f), p5 = new Vector4(0.1818182f), slope = new Vector4(0.08f), off = new Vector4(c);
            for (int i = 0; i < n; i += 4)
            {
                var m = *(Vector4*)(e + i);
                var s = (m - one) / (m + one);
                var z = s * s;
                var p = p0 + z * (p1 + z * (p2 + z * (p3 + z * (p4 + z * p5))));
                *(Vector4*)(x + i) = *(Vector4*)(u + i) + (*(Vector4*)(ln2 + i) + s * p) - slope * *(Vector4*)(x + i) - off;
            }
        }
#endif

        /// <summary>softplus(v - shift) - 0.08 v - c, in place.</summary>
        static void Swoosh(float* x, int n, float shift, float c)
        {
            int i = 0;
#if NET8_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported)
            {
                var one = Vector256.Create(1f);
                for (; i + 8 <= n; i += 8)
                {
                    var v = Avx.LoadVector256(x + i);
                    var u = Avx.Subtract(v, Vector256.Create(shift));
                    var neg = Avx.Or(u, Vector256.Create(-0f));
                    var y = Avx.Add(Avx.Max(u, Vector256<float>.Zero), Ln8(Avx.Add(one, Exp8(neg))));
                    y = Avx.Subtract(Avx.Subtract(y, Avx.Multiply(Vector256.Create(0.08f), v)), Vector256.Create(c));
                    Avx.Store(x + i, y);
                }
            }
            for (; i + 4 <= n; i += 4)
            {
                var v = Vector128.Load(x + i);
                var u = v - Vector128.Create(shift);
                var y = Max4(u, Vector128<float>.Zero) + Ln4(Vector128.Create(1f) + Exp4(-Vector128.Abs(u)));
                (y - Vector128.Create(0.08f) * v - Vector128.Create(c)).Store(x + i);
            }
#else
            for (int b; (b = Math.Min(Block, (n - i) & ~3)) > 0; i += b) SwooshBlock(x + i, b, shift, c);
#endif
            for (; i < n; i++)
            {
                float v = x[i], u = v - shift;
                float y = u > 0f ? u + Ln(1f + Exp(-u)) : Ln(1f + Exp(u));
                x[i] = y - 0.08f * v - c;
            }
        }

        public static void SwooshL(float[] x)
        {
            fixed (float* p = x) Swoosh(p, x.Length, 4f, 0.035f);
        }

        public static void SwooshR(float[] x)
        {
            fixed (float* p = x) Swoosh(p, x.Length, 1f, 0.3132617f);
        }

        /// <summary>0.25 softplus(4 v - 1) - 0.08 v - 0.0783154, in place.</summary>
        public static void Swash(float[] x)
        {
            fixed (float* p = x)
            {
                Scale(p, 4f, x.Length);
                Swoosh(p, x.Length, 1f, 0.3132617f);
                Scale(p, 0.25f, x.Length);
            }
        }

        /// <summary>v * sigmoid(v), in place.</summary>
        public static void Silu(float[] x)
        {
            fixed (float* p = x) MulSigmoid(p, p, p, x.Length);
        }

        /// <summary>y = a * sigmoid(b), n values.</summary>
        public static void MulSigmoid(float* y, float* a, float* b, int n)
        {
            int i = 0;
#if NET8_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported)
            {
                var one = Vector256.Create(1f);
                for (; i + 8 <= n; i += 8)
                {
                    var e = Exp8(Avx.Subtract(Vector256<float>.Zero, Avx.LoadVector256(b + i)));
                    Avx.Store(y + i, Avx.Divide(Avx.LoadVector256(a + i), Avx.Add(one, e)));
                }
            }
            for (; i + 4 <= n; i += 4) (Vector128.Load(a + i) / (Vector128.Create(1f) + Exp4(-Vector128.Load(b + i)))).Store(y + i);
#else
            float* t = stackalloc float[Block];
            for (int l; (l = Math.Min(Block, (n - i) & ~3)) > 0; i += l)
            {
                for (int j = 0; j < l; j += 4) *(Vector4*)(t + j) = Vector4.Zero - *(Vector4*)(b + i + j);
                ExpBlock(t, l);
                for (int j = 0; j < l; j += 4) *(Vector4*)(y + i + j) = *(Vector4*)(a + i + j) / (Vector4.One + *(Vector4*)(t + j));
            }
#endif
            for (; i < n; i++) y[i] = a[i] / (1f + Exp(-b[i]));
        }

        /// <summary>y = a * tanh(b), n values.</summary>
        public static void MulTanh(float* y, float* a, float* b, int n)
        {
            int i = 0;
#if NET8_0_OR_GREATER
            for (; i + 4 <= n; i += 4) (Vector128.Load(a + i) * Tanh4(Vector128.Load(b + i))).Store(y + i);
#endif
            for (; i < n; i++) y[i] = a[i] * Tanh(b[i]);
        }

        /// <summary>y = tanh(a + b), n values.</summary>
        public static void TanhSum(float* y, float* a, float* b, int n)
        {
            int i = 0;
#if NET8_0_OR_GREATER
            for (; i + 4 <= n; i += 4) Tanh4(Vector128.Load(a + i) + Vector128.Load(b + i)).Store(y + i);
#endif
            for (; i < n; i++) y[i] = Tanh(a[i] + b[i]);
        }

        public static void Softmax(float* x, int n)
        {
            float m = float.MinValue;
            for (int k = 0; k < n; k++) if (x[k] > m) m = x[k];
            float s = 0f;
            int i = 0;
#if NET8_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported)
            {
                var sum = Vector256<float>.Zero;
                for (; i + 8 <= n; i += 8)
                {
                    var e = Exp8(Avx.Subtract(Avx.LoadVector256(x + i), Vector256.Create(m)));
                    Avx.Store(x + i, e);
                    sum = Avx.Add(sum, e);
                }
                s = Vector256.Sum(sum);
            }
            else
            {
                var sum = Vector128<float>.Zero;
                for (; i + 4 <= n; i += 4)
                {
                    var e = Exp4(Vector128.Load(x + i) - Vector128.Create(m));
                    e.Store(x + i);
                    sum += e;
                }
                s = Vector128.Sum(sum);
            }
#else
            var total = Vector4.Zero;
            for (int l; (l = Math.Min(Block, (n - i) & ~3)) > 0; i += l)
            {
                for (int j = i; j < i + l; j += 4) *(Vector4*)(x + j) = *(Vector4*)(x + j) - new Vector4(m);
                ExpBlock(x + i, l);
                for (int j = i; j < i + l; j += 4) total += *(Vector4*)(x + j);
            }
            s = total.X + total.Y + total.Z + total.W;
#endif
            for (; i < n; i++)
            {
                float d = x[i] - m;
                // far below the maximum the exponential is lost in the sum anyway
                float e = d < -60f ? 0f : Exp(d);
                x[i] = e;
                s += e;
            }
            Scale(x, 1f / s, n);
        }

        /// <summary>Exact GELU through erf (Abramowitz and Stegun 7.1.26), in place.</summary>
        public static void Gelu(float[] x)
        {
            fixed (float* p = x) Gelu(p, x.Length);
        }

        public static void Gelu(float* x, int n)
        {
            for (int i = 0; i < n; i++)
            {
                float z = x[i] * 0.707106781f, a = Math.Abs(z);
                float t = 1f / (1f + 0.3275911f * a);
                float y = 1f - ((((1.0614054f * t - 1.4531521f) * t + 1.4214137f) * t - 0.28449674f) * t + 0.2548296f) * t * Exp(-z * z);
                x[i] = 0.5f * x[i] * (1f + (z < 0f ? -y : y));
            }
        }

#if NET8_0_OR_GREATER
        // four at a time in portable vectors: ARM, WebAssembly, x86 without AVX2

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector128<float> Max4(Vector128<float> a, Vector128<float> b)
        {
            return PackedSimd.IsSupported ? PackedSimd.PseudoMax(a, b) : Vector128.Max(a, b);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector128<float> Min4(Vector128<float> a, Vector128<float> b)
        {
            return PackedSimd.IsSupported ? PackedSimd.PseudoMin(a, b) : Vector128.Min(a, b);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector128<float> Exp4(Vector128<float> x)
        {
            var t = Min4(Max4(x * Vector128.Create(1.44269504f), Vector128.Create(-126f)), Vector128.Create(126f));
            var i = Vector128.Floor(t);
            var f = t - i;
            var p = f * Vector128.Create(0.001333355f) + Vector128.Create(0.009618129f);
            p = p * f + Vector128.Create(0.05550411f);
            p = p * f + Vector128.Create(0.2402265f);
            p = p * f + Vector128.Create(0.6931472f);
            p = p * f + Vector128.Create(1f);
            // i + 127 + 1.5 * 2^23 has i + 127 in its lowest bits (the conversion to integers is slow in WebAssembly)
            return Vector128.ShiftLeft((i + Vector128.Create(12583039f)).AsInt32(), 23).AsSingle() * p;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector128<float> Ln4(Vector128<float> x)
        {
            var one = Vector128.Create(1f);
            var b = x.AsInt32();
            var e = Vector128.ShiftRightArithmetic(b - Vector128.Create(0x3f3504f3), 23);
            var m = (b - Vector128.ShiftLeft(e, 23)).AsSingle();
            var s = (m - one) / (m + one);
            var z = s * s;
            var p = z * Vector128.Create(0.1818182f) + Vector128.Create(0.2222222f);
            p = p * z + Vector128.Create(0.2857143f);
            p = p * z + Vector128.Create(0.4f);
            p = p * z + Vector128.Create(0.6666667f);
            p = p * z + Vector128.Create(2f);
            // the small integer e as a float, by the same trick
            var ef = (e + Vector128.Create(0x4b400000)).AsSingle() - Vector128.Create(12582912f);
            return ef * Vector128.Create(0.693147181f) + s * p;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector128<float> Tanh4(Vector128<float> x)
        {
            var one = Vector128.Create(1f);
            return one - Vector128.Create(2f) / (Exp4(x + x) + one);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<float> Exp8(Vector256<float> x)
        {
            var t = Avx.Multiply(x, Vector256.Create(1.44269504f));
            t = Avx.Min(Avx.Max(t, Vector256.Create(-126f)), Vector256.Create(126f));
            var i = Avx.Floor(t);
            var f = Avx.Subtract(t, i);
            var p = Fma.MultiplyAdd(f, Vector256.Create(0.001333355f), Vector256.Create(0.009618129f));
            p = Fma.MultiplyAdd(p, f, Vector256.Create(0.05550411f));
            p = Fma.MultiplyAdd(p, f, Vector256.Create(0.2402265f));
            p = Fma.MultiplyAdd(p, f, Vector256.Create(0.6931472f));
            p = Fma.MultiplyAdd(p, f, Vector256.Create(1f));
            var e = Avx2.ShiftLeftLogical(Avx2.Add(Avx.ConvertToVector256Int32(i), Vector256.Create(127)), 23);
            return Avx.Multiply(e.AsSingle(), p);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<float> Ln8(Vector256<float> x)
        {
            var one = Vector256.Create(1f);
            var b = x.AsInt32();
            var e = Avx2.ShiftRightArithmetic(Avx2.Subtract(b, Vector256.Create(0x3f3504f3)), 23);
            var m = Avx2.Subtract(b, Avx2.ShiftLeftLogical(e, 23)).AsSingle();
            var s = Avx.Divide(Avx.Subtract(m, one), Avx.Add(m, one));
            var z = Avx.Multiply(s, s);
            var p = Fma.MultiplyAdd(z, Vector256.Create(0.1818182f), Vector256.Create(0.2222222f));
            p = Fma.MultiplyAdd(p, z, Vector256.Create(0.2857143f));
            p = Fma.MultiplyAdd(p, z, Vector256.Create(0.4f));
            p = Fma.MultiplyAdd(p, z, Vector256.Create(0.6666667f));
            p = Fma.MultiplyAdd(p, z, Vector256.Create(2f));
            return Fma.MultiplyAdd(Avx.ConvertToVector256Single(e), Vector256.Create(0.693147181f), Avx.Multiply(s, p));
        }
#endif

        #endregion

        #region Vector loops

        /// <summary>y += x</summary>
        public static void Add(float* y, float* x, int n)
        {
            int i = 0;
            for (; i + W <= n; i += W) *(Vec*)(y + i) = *(Vec*)(y + i) + *(Vec*)(x + i);
            for (; i < n; i++) y[i] += x[i];
        }

        public static void Add(float[] y, int yo, float[] x, int xo, int n)
        {
            fixed (float* a = y, b = x) Add(a + yo, b + xo, n);
        }

        /// <summary>y *= s</summary>
        public static void Scale(float* y, float s, int n)
        {
            var v = new Vec(s);
            int i = 0;
            for (; i + W <= n; i += W) *(Vec*)(y + i) = *(Vec*)(y + i) * v;
            for (; i < n; i++) y[i] *= s;
        }

        /// <summary>y *= x</summary>
        public static void Mul(float* y, float* x, int n)
        {
            int i = 0;
            for (; i + W <= n; i += W) *(Vec*)(y + i) = *(Vec*)(y + i) * *(Vec*)(x + i);
            for (; i < n; i++) y[i] *= x[i];
        }

        /// <summary>y += s * x</summary>
        public static void Axpy(float* y, float s, float* x, int n)
        {
            var v = new Vec(s);
            int i = 0;
            for (; i + W <= n; i += W) *(Vec*)(y + i) = *(Vec*)(y + i) + v * *(Vec*)(x + i);
            for (; i < n; i++) y[i] += s * x[i];
        }

        /// <summary>x = orig + (x - orig) * scale</summary>
        public static void Bypass(float* x, float* orig, float* scale, int n)
        {
            int i = 0;
            for (; i + W <= n; i += W)
            {
                var o = *(Vec*)(orig + i);
                *(Vec*)(x + i) = o + (*(Vec*)(x + i) - o) * *(Vec*)(scale + i);
            }
            for (; i < n; i++) x[i] = orig[i] + (x[i] - orig[i]) * scale[i];
        }

        /// <summary>Sum of (x - b)^2</summary>
        public static float SumDiffSq(float* x, float* b, int n)
        {
            var s = new Vec(0f);
            int i = 0;
            for (; i + W <= n; i += W)
            {
                var d = *(Vec*)(x + i) - *(Vec*)(b + i);
                s += d * d;
            }
            float r = 0f;
            float* t = (float*)&s;
            for (int l = 0; l < W; l++) r += t[l];
            for (; i < n; i++) r += (x[i] - b[i]) * (x[i] - b[i]);
            return r;
        }

        /// <summary>Sum of x^2</summary>
        public static float SumSq(float* x, int n)
        {
            var s = new Vec(0f);
            int i = 0;
            for (; i + W <= n; i += W) s += *(Vec*)(x + i) * *(Vec*)(x + i);
            float r = 0f;
            float* t = (float*)&s;
            for (int l = 0; l < W; l++) r += t[l];
            for (; i < n; i++) r += x[i] * x[i];
            return r;
        }

        /// <summary>
        /// o[c] = init[c] + sum over rows u of w[u * d + c] * x[u * d + c]: a depthwise convolution at one position,
        /// four vectors of channels at a time held in registers over all taps.
        /// </summary>
        public static void Taps(float* o, float* init, float* w, float* x, int rows, int d)
        {
            int c = 0, w1 = W, w2 = 2 * W, w3 = 3 * W;
            for (; c + 4 * W <= d; c += 4 * W)
            {
                Vec a0 = *(Vec*)(init + c), a1 = *(Vec*)(init + c + w1), a2 = *(Vec*)(init + c + w2), a3 = *(Vec*)(init + c + w3);
                float* pw = w + c, px = x + c;
                for (int u = 0; u < rows; u++, pw += d, px += d)
                {
                    a0 += *(Vec*)pw * *(Vec*)px;
                    a1 += *(Vec*)(pw + w1) * *(Vec*)(px + w1);
                    a2 += *(Vec*)(pw + w2) * *(Vec*)(px + w2);
                    a3 += *(Vec*)(pw + w3) * *(Vec*)(px + w3);
                }
                *(Vec*)(o + c) = a0;
                *(Vec*)(o + c + w1) = a1;
                *(Vec*)(o + c + w2) = a2;
                *(Vec*)(o + c + w3) = a3;
            }
            for (; c < d; c++)
            {
                float a = init[c];
                for (int u = 0; u < rows; u++) a += w[u * d + c] * x[u * d + c];
                o[c] = a;
            }
        }

        #endregion
    }

    /// <summary>
    /// A weight matrix n x k (row j: the weights of output j) with an optional bias, stored as panels of 16 outputs,
    /// k-major inside a panel. Weights are floats, or int4 / int8 codes with one scale per group of a row that are
    /// widened to floats one panel at a time.
    /// </summary>
    internal sealed unsafe partial class Linear
    {
        const int NR = 16;

        public readonly int N, K;

        /// <summary>Whether products are computed on 8-bit integers.</summary>
#if NET8_0_OR_GREATER
        public bool IsInteger => codes != null;
#else
        public bool IsInteger => false;
#endif

        public float[] Bias;
        float[] f;             // float panels: ceil(N / 16) x K x 16
        byte[] q;              // int4: 8 bytes per k step (outputs 2i, 2i + 1: low, high nibble); int8: 16 bytes
        float[] scales;        // panels x groups x 16
        int group;
        bool int4;

        static readonly double[] nibblePairs = MakeNibblePairs();

        Linear(int n, int k) { N = n; K = k; }

        int Panels => (N + NR - 1) / NR;

        float[] NewPanels() => N % NR == 0 ? Buffers.Rent(Panels * K * NR) : Buffers.RentZeros(Panels * K * NR);

        /// <summary>Ends the use of a matrix made for one product.</summary>
        public void Release()
        {
            Buffers.Return(f);
            f = null;
        }

        #region Construction

        public static Linear FromRows(float[] w, int n, int k) => FromStridedRows(w, 0, n, k, k);

        public static Linear FromStridedRows(float[] w, int from, int n, int k, int stride)
        {
            var r = new Linear(n, k);
            r.f = r.NewPanels();
            fixed (float* src = w, dst = r.f)
                for (int j = 0; j < n; j++)
                {
                    float* s = src + from + j * stride, d = dst + j / NR * k * NR + j % NR;
                    for (int p = 0; p < k; p++) d[p * NR] = s[p];
                }
            return r;
        }

        /// <summary>From k rows of n columns (the transposed layout), each row starting at from + p * stride.</summary>
        public static Linear FromStridedCols(float[] w, int from, int k, int n, int stride)
        {
            var r = new Linear(n, k);
            r.f = r.NewPanels();
            for (int p = 0; p < k; p++)
                for (int j = 0; j < n; j += NR)
                    Buffer.BlockCopy(w, (from + p * stride + j) * 4, r.f, (j / NR * k + p) * NR * 4, Math.Min(NR, n - j) * 4);
            return r;
        }

        /// <summary>integer: multiply on 8-bit integers, where the CPU has the instructions.</summary>
        public static Linear FromCodes(int n, int k, int group, bool int4, bool integer, Func<int, int, sbyte> code, Func<int, int, float> scale)
        {
#if NET8_0_OR_GREATER
            if (integer && IntegerSupported) return IntegerFromCodes(n, k, group, int4, code, scale);
#endif
            var r = new Linear(n, k) { group = group, int4 = int4 };
            int step = int4 ? 8 : 16, ng = k / group;
            r.q = new byte[r.Panels * k * step];
            r.scales = new float[r.Panels * ng * NR];
            if (int4)
                for (int i = 0; i < r.q.Length; i++) r.q[i] = 0x88;     // zero is stored as 8
            for (int j = 0; j < n; j++)
            {
                int jp = j / NR, l = j % NR;
                for (int p = 0; p < k; p++)
                {
                    int v = code(j, p), at = (jp * k + p) * step;
                    if (int4)
                    {
                        int b = r.q[at + l / 2], nib = v + 8;
                        r.q[at + l / 2] = (byte)(l % 2 == 0 ? (b & 0xf0) | nib : (b & 0x0f) | nib << 4);
                    }
                    else r.q[at + l] = (byte)v;
                }
                for (int c = 0; c < ng; c++) r.scales[(jp * ng + c) * NR + l] = scale(j, c);
            }
            return r;
        }

        /// <summary>Trades memory for speed: the decoder multiplies one or a few rows at a time.</summary>
        public Linear Widened()
        {
            if (q == null) return this;
#if NET8_0_OR_GREATER
            if (FewRows) return this;
#endif
            var r = new Linear(N, K) { Bias = Bias, f = new float[Panels * K * NR] };
            fixed (float* d = r.f)
                for (int jp = 0; jp < Panels; jp++) Widen(jp, d + jp * K * NR);
            return r;
        }

        #endregion

        #region Widening

        /// <summary>For every byte of two int4 codes: the two floats, as one 8-byte value.</summary>
        static double[] MakeNibblePairs()
        {
            var t = new double[256];
            fixed (double* p = t)
                for (int b = 0; b < 256; b++)
                {
                    ((float*)(p + b))[0] = (b & 15) - 8;
                    ((float*)(p + b))[1] = (b >> 4) - 8;
                }
            return t;
        }

        void Widen(int jp, float* o)
        {
            int ng = K / group;
            fixed (byte* qp = q)
            fixed (float* sp = scales)
            {
                byte* b = qp + (long)jp * K * (int4 ? 8 : 16);
                float* s = sp + jp * ng * NR;
#if NET8_0_OR_GREATER
                if (Avx2.IsSupported)
                {
                    var eight = Vector128.Create((sbyte)8);
                    for (int c = 0; c < ng; c++, s += NR)
                    {
                        var s0 = Avx.LoadVector256(s);
                        var s1 = Avx.LoadVector256(s + 8);
                        for (int p = 0; p < group; p++, o += NR)
                        {
                            Vector128<sbyte> v;
                            if (int4)
                            {
                                var x = Sse2.LoadScalarVector128((ulong*)b).AsByte();
                                var mask = Vector128.Create((byte)15);
                                var lo = Sse2.And(x, mask);
                                var hi = Sse2.And(Sse2.ShiftRightLogical(x.AsUInt16(), 4).AsByte(), mask);
                                v = Sse2.Subtract(Sse2.UnpackLow(lo, hi).AsSByte(), eight);
                                b += 8;
                            }
                            else
                            {
                                v = Sse2.LoadVector128((sbyte*)b);
                                b += 16;
                            }
                            Avx.Store(o, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(v)), s0));
                            Avx.Store(o + 8, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(v, 8))), s1));
                        }
                    }
                    return;
                }
#endif
                // two passes over a group (codes to floats, then scales): a vector load right after two halves of it
                // were stored separately would stall
                fixed (double* tab = nibblePairs)
                    for (int c = 0; c < ng; c++, s += NR)
                    {
                        float* start = o;
                        if (int4)
                        {
                            double* d = (double*)o;
                            for (int i = 0; i < group * 8; i++) d[i] = tab[b[i]];
                            b += group * 8;
                        }
                        else
                        {
                            for (int i = 0; i < group * 16; i++) o[i] = (sbyte)b[i];
                            b += group * 16;
                        }
                        o = start;
                        Four s0 = *(Four*)s, s1 = *(Four*)(s + 4), s2 = *(Four*)(s + 8), s3 = *(Four*)(s + 12);
                        for (int p = 0; p < group; p++, o += NR)
                        {
                            *(Four*)o = *(Four*)o * s0;
                            *(Four*)(o + 4) = *(Four*)(o + 4) * s1;
                            *(Four*)(o + 8) = *(Four*)(o + 8) * s2;
                            *(Four*)(o + 12) = *(Four*)(o + 12) * s3;
                        }
                    }
            }
        }

        #endregion

        #region Product

        /// <summary>m rows of K values (from xo on) times the transposed weights, plus the bias: m x N.</summary>
        public float[] Apply(float[] x, int xo, int m)
        {
            if (xo < 0 || m < 0 || x.Length - xo < (long)m * K) throw new ArgumentException("matrix product: input too short");
#if NET8_0_OR_GREATER
            if (codes != null) return ApplyInteger(x, xo, m);
#endif
            var o = Buffers.Rent(m * N);
            fixed (float* xp = x, op = o)
            {
                float* a = xp + xo, r = op;
                int np = Panels;
#if NET8_0_OR_GREATER
                if (m <= 8 && FewRows)
                {
                    int parts = Work.Threads > 1 && (long)m * N * K >= Work.MinWork ? Math.Min(np, Work.Threads * 2) : 1;
                    Work.For(parts, i => MultiplyFewRows(a, m, r, (int)((long)np * i / parts), (int)((long)np * (i + 1) / parts)));
                    return o;
                }
#endif
                if (Work.Threads > 1 && np > 1 && (long)m * N * K >= Work.MinWork)
                {
                    int tasks = Math.Min(np, Work.Threads * 2);
                    Work.For(tasks, i => Multiply(a, m, r, (int)((long)np * i / tasks), (int)((long)np * (i + 1) / tasks)));
                }
                else Multiply(a, m, r, 0, np);
            }
            return o;
        }

        [ThreadStatic] static float[] scratch, tail;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
#if NET8_0_OR_GREATER
        static Four Splat(float x) => Vector128.Create(x);
#else
        static Four Splat(float x) => new Four(x);
#endif

        void Multiply(float* a, int m, float* o, int p0, int p1)
        {
            float* init = stackalloc float[NR], tile = stackalloc float[NR * 6];
            float[] wide = null;
            if (f == null)
            {
                if (scratch == null || scratch.Length < K * NR) scratch = new float[K * NR];
                wide = scratch;
            }
            int rest = 0;       // 2 to 5 last rows: padded to six, as six cost little more than one
#if NET8_0_OR_GREATER
            if (Fma.IsSupported && m % 6 > 1)
            {
                rest = m % 6;
                if (tail == null || tail.Length < 6 * K) tail = new float[6 * K];
                fixed (float* t = tail)
                    for (int h = 0; h < 6; h++)
                        Buffer.MemoryCopy(a + (long)(m - rest + Math.Min(h, rest - 1)) * K, t + h * K, K * 4L, K * 4L);
            }
#endif
            fixed (float* fp = f, wp = wide, tp = tail)
                for (int jp = p0; jp < p1; jp++)
                {
                    float* w = fp + (long)jp * K * NR;
                    if (f == null)
                    {
                        Widen(jp, wp);
                        w = wp;
                    }
                    int j0 = jp * NR, cols = Math.Min(NR, N - j0);
                    for (int l = 0; l < NR; l++) init[l] = Bias != null && l < cols ? Bias[j0 + l] : 0f;
                    int i = 0;
                    while (i < m)
                    {
                        bool padded = rest > 0 && m - i == rest, whole = cols == NR && !padded;
                        float* d = whole ? o + (long)i * N + j0 : tile;
                        int stride = whole ? N : NR, r;
#if NET8_0_OR_GREATER
                        if (Fma.IsSupported)
                        {
                            r = m - i >= 6 ? 6 : padded ? rest : 1;
                            if (padded) Kernel6(tp, K, w, init, d, stride);
                            else if (r == 6) Kernel6(a + (long)i * K, K, w, init, d, stride);
                            else Kernel1(a + (long)i * K, K, w, init, d);
                        }
                        else
#elif TINYASR_VECTOR_T
                        if (Vector<float>.Count == 8)
                        {
                            r = m - i >= 4 ? 4 : 1;
                            if (r == 4) Kernel4x8(a + (long)i * K, K, w, init, d, stride);
                            else Kernel1x8(a + (long)i * K, K, w, init, d);
                        }
                        else
#endif
                        {
                            r = m - i >= 2 ? 2 : 1;
                            if (r == 2) Kernel2x4(a + (long)i * K, K, w, init, d, stride);
                            else Kernel1x4(a + (long)i * K, K, w, init, d);
                        }
                        if (!whole)
                            for (int h = 0; h < r; h++)
                                for (int l = 0; l < cols; l++) o[(long)(i + h) * N + j0 + l] = tile[h * NR + l];
                        i += r;
                    }
                }
        }

#if TINYASR_VECTOR_T && !NET8_0_OR_GREATER
        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Kernel4x8(float* a, int k, float* w, float* init, float* o, int stride)
        {
            Vec i0 = *(Vec*)init, i1 = *(Vec*)(init + 8);
            Vec a0 = i0, a1 = i1, b0 = i0, b1 = i1, c0 = i0, c1 = i1, d0 = i0, d1 = i1;
            float* b = a + k, c = b + k, d = c + k;
            for (int p = 0; p < k; p++, w += NR)
            {
                Vec w0 = *(Vec*)w, w1 = *(Vec*)(w + 8);
                var x = new Vec(a[p]);
                a0 += w0 * x;
                a1 += w1 * x;
                x = new Vec(b[p]);
                b0 += w0 * x;
                b1 += w1 * x;
                x = new Vec(c[p]);
                c0 += w0 * x;
                c1 += w1 * x;
                x = new Vec(d[p]);
                d0 += w0 * x;
                d1 += w1 * x;
            }
            *(Vec*)o = a0;
            *(Vec*)(o + 8) = a1;
            o += stride;
            *(Vec*)o = b0;
            *(Vec*)(o + 8) = b1;
            o += stride;
            *(Vec*)o = c0;
            *(Vec*)(o + 8) = c1;
            o += stride;
            *(Vec*)o = d0;
            *(Vec*)(o + 8) = d1;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Kernel1x8(float* a, int k, float* w, float* init, float* o)
        {
            Vec a0 = *(Vec*)init, a1 = *(Vec*)(init + 8);
            for (int p = 0; p < k; p++, w += NR)
            {
                var x = new Vec(a[p]);
                a0 += *(Vec*)w * x;
                a1 += *(Vec*)(w + 8) * x;
            }
            *(Vec*)o = a0;
            *(Vec*)(o + 8) = a1;
        }
#endif

        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Kernel2x4(float* a, int k, float* w, float* init, float* o, int stride)
        {
            Four a0 = *(Four*)init, a1 = *(Four*)(init + 4), a2 = *(Four*)(init + 8), a3 = *(Four*)(init + 12);
            Four b0 = a0, b1 = a1, b2 = a2, b3 = a3;
            float* a2nd = a + k;
            for (int p = 0; p < k; p++, w += NR)
            {
                Four x = Splat(a[p]), y = Splat(a2nd[p]);
                Four v = *(Four*)w;
                a0 += v * x;
                b0 += v * y;
                v = *(Four*)(w + 4);
                a1 += v * x;
                b1 += v * y;
                v = *(Four*)(w + 8);
                a2 += v * x;
                b2 += v * y;
                v = *(Four*)(w + 12);
                a3 += v * x;
                b3 += v * y;
            }
            *(Four*)o = a0;
            *(Four*)(o + 4) = a1;
            *(Four*)(o + 8) = a2;
            *(Four*)(o + 12) = a3;
            o += stride;
            *(Four*)o = b0;
            *(Four*)(o + 4) = b1;
            *(Four*)(o + 8) = b2;
            *(Four*)(o + 12) = b3;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Kernel1x4(float* a, int k, float* w, float* init, float* o)
        {
            Four a0 = *(Four*)init, a1 = *(Four*)(init + 4), a2 = *(Four*)(init + 8), a3 = *(Four*)(init + 12);
            for (int p = 0; p < k; p++, w += NR)
            {
                var x = Splat(a[p]);
                a0 += *(Four*)w * x;
                a1 += *(Four*)(w + 4) * x;
                a2 += *(Four*)(w + 8) * x;
                a3 += *(Four*)(w + 12) * x;
            }
            *(Four*)o = a0;
            *(Four*)(o + 4) = a1;
            *(Four*)(o + 8) = a2;
            *(Four*)(o + 12) = a3;
        }

#if NET8_0_OR_GREATER
        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Kernel6(float* a, int k, float* w, float* init, float* o, int stride)
        {
            Vector256<float> i0 = Avx.LoadVector256(init), i1 = Avx.LoadVector256(init + 8);
            Vector256<float> a0 = i0, a1 = i1, b0 = i0, b1 = i1, c0 = i0, c1 = i1, d0 = i0, d1 = i1, e0 = i0, e1 = i1, f0 = i0, f1 = i1;
            float* a3 = a + 3 * k;
            long k2 = 2 * (long)k;
            for (int p = 0; p < k; p++, a++, a3++, w += NR)
            {
                Vector256<float> w0 = Avx.LoadVector256(w), w1 = Avx.LoadVector256(w + 8);
                var x = Avx.BroadcastScalarToVector256(a);
                a0 = Fma.MultiplyAdd(w0, x, a0);
                a1 = Fma.MultiplyAdd(w1, x, a1);
                x = Avx.BroadcastScalarToVector256(a + k);
                b0 = Fma.MultiplyAdd(w0, x, b0);
                b1 = Fma.MultiplyAdd(w1, x, b1);
                x = Avx.BroadcastScalarToVector256(a + k2);
                c0 = Fma.MultiplyAdd(w0, x, c0);
                c1 = Fma.MultiplyAdd(w1, x, c1);
                x = Avx.BroadcastScalarToVector256(a3);
                d0 = Fma.MultiplyAdd(w0, x, d0);
                d1 = Fma.MultiplyAdd(w1, x, d1);
                x = Avx.BroadcastScalarToVector256(a3 + k);
                e0 = Fma.MultiplyAdd(w0, x, e0);
                e1 = Fma.MultiplyAdd(w1, x, e1);
                x = Avx.BroadcastScalarToVector256(a3 + k2);
                f0 = Fma.MultiplyAdd(w0, x, f0);
                f1 = Fma.MultiplyAdd(w1, x, f1);
            }
            Avx.Store(o, a0);
            Avx.Store(o + 8, a1);
            o += stride;
            Avx.Store(o, b0);
            Avx.Store(o + 8, b1);
            o += stride;
            Avx.Store(o, c0);
            Avx.Store(o + 8, c1);
            o += stride;
            Avx.Store(o, d0);
            Avx.Store(o + 8, d1);
            o += stride;
            Avx.Store(o, e0);
            Avx.Store(o + 8, e1);
            o += stride;
            Avx.Store(o, f0);
            Avx.Store(o + 8, f1);
        }

        /// <summary>int8 codes with one scale per output: these can be widened in registers, without a float copy.</summary>
        bool FewRows => q != null && !int4 && group == K && Fma.IsSupported && Avx2.IsSupported;

        /// <summary>
        /// A few rows in floats (decoding): a pass over the codes, a quarter of the size of the floats, for up to four
        /// rows; the scale of an output is applied to its sum.
        /// </summary>
        void MultiplyFewRows(float* a, int m, float* o, int p0, int p1)
        {
            float* tile = stackalloc float[NR * 4];
            fixed (byte* qp = q)
            fixed (float* sp = scales, bp = Bias)
                for (int jp = p0; jp < p1; jp++)
                {
                    sbyte* w = (sbyte*)qp + (long)jp * K * NR;
                    int j0 = jp * NR, cols = Math.Min(NR, N - j0);
                    for (int i = 0; i < m; i += 4)
                    {
                        int rows = Math.Min(4, m - i);
                        float* x = a + (long)i * K;
                        if (rows == 1) Codes1(x, K, w, sp + j0, tile);
                        else Codes4(x, x + K, x + Math.Min(2, rows - 1) * (long)K, x + (rows - 1) * (long)K, K, w, sp + j0, tile);
                        for (int h = 0; h < rows; h++)
                        {
                            float* d = o + (long)(i + h) * N + j0;
                            for (int l = 0; l < cols; l++) d[l] = tile[h * NR + l] + (bp == null ? 0f : bp[j0 + l]);
                        }
                    }
                }
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Codes4(float* a, float* b, float* c, float* d, int k, sbyte* w, float* s, float* o)
        {
            Vector256<float> a0 = Vector256<float>.Zero, a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
            for (int p = 0; p < k; p++, w += NR)
            {
                var w0 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w));
                var w1 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w + 8));
                var x = Avx.BroadcastScalarToVector256(a + p);
                a0 = Fma.MultiplyAdd(w0, x, a0);
                a1 = Fma.MultiplyAdd(w1, x, a1);
                x = Avx.BroadcastScalarToVector256(b + p);
                b0 = Fma.MultiplyAdd(w0, x, b0);
                b1 = Fma.MultiplyAdd(w1, x, b1);
                x = Avx.BroadcastScalarToVector256(c + p);
                c0 = Fma.MultiplyAdd(w0, x, c0);
                c1 = Fma.MultiplyAdd(w1, x, c1);
                x = Avx.BroadcastScalarToVector256(d + p);
                d0 = Fma.MultiplyAdd(w0, x, d0);
                d1 = Fma.MultiplyAdd(w1, x, d1);
            }
            Vector256<float> s0 = Avx.LoadVector256(s), s1 = Avx.LoadVector256(s + 8);
            Avx.Store(o, Avx.Multiply(a0, s0));
            Avx.Store(o + 8, Avx.Multiply(a1, s1));
            Avx.Store(o + 16, Avx.Multiply(b0, s0));
            Avx.Store(o + 24, Avx.Multiply(b1, s1));
            Avx.Store(o + 32, Avx.Multiply(c0, s0));
            Avx.Store(o + 40, Avx.Multiply(c1, s1));
            Avx.Store(o + 48, Avx.Multiply(d0, s0));
            Avx.Store(o + 56, Avx.Multiply(d1, s1));
        }

        /// <summary>One row; two steps at a time into separate sums, so that they do not wait for each other.</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Codes1(float* a, int k, sbyte* w, float* s, float* o)
        {
            Vector256<float> a0 = Vector256<float>.Zero, a1 = a0, b0 = a0, b1 = a0;
            int p = 0;
            for (; p + 2 <= k; p += 2, w += 2 * NR)
            {
                var x = Avx.BroadcastScalarToVector256(a + p);
                var y = Avx.BroadcastScalarToVector256(a + p + 1);
                a0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w)), x, a0);
                a1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w + 8)), x, a1);
                b0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w + 16)), y, b0);
                b1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w + 24)), y, b1);
            }
            if (p < k)
            {
                var x = Avx.BroadcastScalarToVector256(a + p);
                a0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w)), x, a0);
                a1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w + 8)), x, a1);
            }
            Avx.Store(o, Avx.Multiply(Avx.Add(a0, b0), Avx.LoadVector256(s)));
            Avx.Store(o + 8, Avx.Multiply(Avx.Add(a1, b1), Avx.LoadVector256(s + 8)));
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static void Kernel1(float* a, int k, float* w, float* init, float* o)
        {
            Vector256<float> a0 = Avx.LoadVector256(init), a1 = Avx.LoadVector256(init + 8);
            for (int p = 0; p < k; p++, w += NR)
            {
                var x = Avx.BroadcastScalarToVector256(a + p);
                a0 = Fma.MultiplyAdd(Avx.LoadVector256(w), x, a0);
                a1 = Fma.MultiplyAdd(Avx.LoadVector256(w + 8), x, a1);
            }
            Avx.Store(o, a0);
            Avx.Store(o + 8, a1);
        }
#endif

        #endregion
    }
}
