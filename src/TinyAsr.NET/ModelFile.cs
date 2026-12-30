using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

namespace TinyAsr
{
    /// <summary>A .tzf model file: settings, tensors (float, or int4 / int8 codes with scales) and the vocabulary.</summary>
    internal sealed class ModelFile
    {
        internal sealed class Tensor
        {
            public int[] Dims;
            public bool Integer;
            public int Bits, Group, Row;        // Row: padded row length, a multiple of Group
            public int Raw, Scales;
            public bool HalfScales;
        }

        readonly byte[] b;
        int pos;
        readonly Dictionary<string, Tensor> tensors = new Dictionary<string, Tensor>();

        public readonly Dictionary<string, int> Settings = new Dictionary<string, int>();
        public readonly Dictionary<string, string> Text = new Dictionary<string, string>();
        public readonly string[] Pieces;

        /// <summary>Whether matrices are multiplied on integers where possible.</summary>
        public bool Integer;

        #region Parsing

        public ModelFile(byte[] data)
        {
            b = data;
            try
            {
                string magic = Encoding.ASCII.GetString(b, Skip(4), 4);
                if (magic.Length != 4 || !magic.StartsWith("TZF") || magic[3] < '1' || magic[3] > '7')
                    throw new InvalidDataException("not a tinyasr model file");
                int version = magic[3] - '0';
                for (int n = Count(); n > 0; n--)
                {
                    string k = Str();
                    Settings[k] = BitConverter.ToInt32(b, Skip(4));
                }
                if (version >= 3)
                    for (int n = Count(); n > 0; n--)
                    {
                        string k = Str();
                        Text[k] = Str();
                    }
                for (int n = Count(); n > 0; n--)
                {
                    string k = Str();
                    tensors[k] = ReadTensor(version >= 2);
                }
                Pieces = new string[Count()];
                for (int i = 0; i < Pieces.Length; i++) Pieces[i] = Str();
            }
            catch (Exception e) when (e is ArgumentException || e is OverflowException || e is IndexOutOfRangeException)
            {
                throw new InvalidDataException("model file: truncated or corrupted", e);
            }
        }

        Tensor ReadTensor(bool typed)
        {
            var t = new Tensor { Integer = typed && b[Skip(1)] == 1 };
            t.Dims = new int[b[Skip(1)]];
            long n = 1;
            for (int i = 0; i < t.Dims.Length; i++)
            {
                t.Dims[i] = Count();
                n = checked(n * t.Dims[i]);
            }
            if (!t.Integer)
            {
                Align();
                t.Raw = Skip(checked(n * 4));
                return t;
            }
            t.Bits = b[Skip(1)];
            t.Group = Count();
            t.HalfScales = b[Skip(1)] == 1;
            if (t.Dims.Length == 0 || n == 0 || t.Group == 0 || (t.Bits != 4 && t.Bits != 8))
                throw new InvalidDataException("model file: corrupted tensor header");
            Align();
            t.Row = checked((int)((n / t.Dims[0] + t.Group - 1) / t.Group * t.Group));
            long total = checked((long)t.Dims[0] * t.Row);
            t.Raw = Skip(t.Bits == 8 ? total : (total + 1) / 2);
            Align();
            t.Scales = Skip(total / t.Group * (t.HalfScales ? 2 : 4));
            return t;
        }

        int Skip(long n)
        {
            if (n < 0 || n > b.Length - pos) throw new InvalidDataException("model file: truncated");
            int at = pos;
            pos += (int)n;
            return at;
        }

        void Align() => Skip((4 - pos % 4) % 4);

        int Count()
        {
            int v = BitConverter.ToInt32(b, Skip(4));
            if (v < 0) throw new InvalidDataException("model file: corrupted");
            return v;
        }

        string Str()
        {
            int n = BitConverter.ToUInt16(b, Skip(2));
            return Encoding.UTF8.GetString(b, Skip(n), n);
        }

        #endregion

        #region Values

        /// <summary>A setting that must lie in lo..hi.</summary>
        public int Setting(string k, int lo, int hi)
        {
            int v;
            if (!Settings.TryGetValue(k, out v) || v < lo || v > hi)
                throw new InvalidDataException("model file: setting '" + k + "' is missing or out of range");
            return v;
        }

        public bool Has(string k) => tensors.ContainsKey(k);

        public Tensor Get(string k)
        {
            Tensor t;
            if (!tensors.TryGetValue(k, out t)) throw new InvalidDataException("model file: tensor '" + k + "' is missing");
            return t;
        }

        /// <summary>Values per row: the product of all dimensions but the first.</summary>
        public static int Columns(Tensor t)
        {
            int n = 1;
            for (int i = 1; i < t.Dims.Length; i++) n *= t.Dims[i];
            return n;
        }

        public sbyte Code(Tensor t, int r, int c)
        {
            int i = r * t.Row + c;
            if (t.Bits == 8) return (sbyte)b[t.Raw + i];
            int v = b[t.Raw + i / 2];
            return (sbyte)((i % 2 == 0 ? v & 15 : v >> 4) - 8);
        }

        public float ScaleOf(Tensor t, int r, int c)
        {
            int i = r * (t.Row / t.Group) + c / t.Group;
            return t.HalfScales ? Half(BitConverter.ToUInt16(b, t.Scales + i * 2)) : BitConverter.ToSingle(b, t.Scales + i * 4);
        }

        public static float Half(int h)
        {
            int e = (h >> 10) & 31, m = h & 1023;
            double v = e == 0 ? m * Math.Pow(2, -24) : e == 31 ? (m == 0 ? double.PositiveInfinity : double.NaN) : (1024 + m) * Math.Pow(2, e - 25);
            return (float)((h & 0x8000) != 0 ? -v : v);
        }

        public float[] Floats(Tensor t)
        {
            int rows = t.Dims.Length == 0 ? 1 : t.Dims[0], cols = Columns(t);
            var v = new float[checked(rows * cols)];
            if (!t.Integer)
            {
                Buffer.BlockCopy(b, t.Raw, v, 0, v.Length * 4);
                return v;
            }
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c += t.Group)
                {
                    float s = ScaleOf(t, r, c);
                    for (int i = c; i < Math.Min(cols, c + t.Group); i++) v[r * cols + i] = Code(t, r, i) * s;
                }
            return v;
        }

        /// <summary>A tensor of exactly n values.</summary>
        public float[] Vec(string k, int n)
        {
            var v = Floats(Get(k));
            if (v.Length != n) throw BadShape(k);
            return v;
        }

        public float Scalar(string k) => Vec(k, 1)[0];

        public static InvalidDataException BadShape(string k) => new InvalidDataException("model file: tensor '" + k + "' has an unexpected shape");

        #endregion

        #region Matrices

        /// <summary>name.weight (n x k; n = 0: any) and, with bias, name.bias.</summary>
        public Linear Linear(string name, bool bias, int n, int k)
        {
            var l = Matrix(name + ".weight", n, k, null);
            if (bias) l.Bias = Vec(name + ".bias", l.N);
            return l;
        }

        /// <summary>
        /// The matrix `name`; perm: the file's column for each column wanted (only for a row with a single scale).
        /// floats: never multiplied on integers, for the layers where rounded activations would cost accuracy.
        /// Codes stay integer when the groups tile the row in steps of 16, else they become floats.
        /// </summary>
        public Linear Matrix(string name, int n, int k, Func<int, int> perm, bool floats = false)
        {
            var t = Get(name);
            if (t.Dims.Length == 0 || t.Dims[0] == 0 || (n != 0 && t.Dims[0] != n) || Columns(t) != k) throw BadShape(name);
            n = t.Dims[0];
            bool tiles = t.Integer && t.Row == k && t.Group % 16 == 0 && (perm == null || t.Group == k);
            if (tiles)
                return TinyAsr.Linear.FromCodes(n, k, t.Group, t.Bits == 4, Integer && !floats, (j, p) => Code(t, j, perm == null ? p : perm(p)), (j, c) => ScaleOf(t, j, c * t.Group));
            var v = Floats(t);
            if (perm != null)
            {
                var w = new float[v.Length];
                for (int j = 0; j < n; j++)
                    for (int p = 0; p < k; p++) w[j * k + p] = v[j * k + perm(p)];
                v = w;
            }
            return TinyAsr.Linear.FromRows(v, n, k);
        }

        /// <summary>A tensor of rows x cols values, transposed.</summary>
        public float[] Transposed(string k, int rows, int cols) => Transpose(Vec(k, rows * cols), 0, rows, cols);

        public static float[] Transpose(float[] v, int from, int rows, int cols)
        {
            var t = new float[rows * cols];
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++) t[c * rows + r] = v[from + r * cols + c];
            return t;
        }

        #endregion
    }
}
