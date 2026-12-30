using System;
using System.Collections.Generic;

namespace TinyAsr
{
    /// <summary>
    /// Arrays reused within one encoder pass, whose layers ask for the same few sizes again and again. Nothing is kept
    /// between passes. Outside a pass Rent allocates and Return does nothing.
    /// </summary>
    internal sealed class Buffers
    {
        [ThreadStatic] static Buffers current;

        readonly Dictionary<int, Stack<float[]>> free = new Dictionary<int, Stack<float[]>>();

        /// <summary>The pass this thread works for.</summary>
        public static Buffers Current
        {
            get { return current; }
            set { current = value; }
        }

        /// <summary>An array of exactly n values with any content.</summary>
        public static float[] Rent(int n)
        {
            var b = current;
            if (b != null)
                lock (b.free)
                {
                    Stack<float[]> s;
                    if (b.free.TryGetValue(n, out s) && s.Count > 0) return s.Pop();
                }
            return new float[n];
        }

        /// <summary>An array of n zeros.</summary>
        public static float[] RentZeros(int n)
        {
            var a = Rent(n);
            Array.Clear(a, 0, n);
            return a;
        }

        /// <summary>Gives an array back; the caller must not use it any more.</summary>
        public static void Return(float[] a)
        {
            var b = current;
            if (b == null || a == null) return;
            lock (b.free)
            {
                Stack<float[]> s;
                if (!b.free.TryGetValue(a.Length, out s)) b.free[a.Length] = s = new Stack<float[]>();
                s.Push(a);
            }
        }
    }
}
