using System;
using System.Runtime.ExceptionServices;
using System.Threading;

namespace TinyAsr
{
    /// <summary>
    /// Splits big steps over threads. The results do not depend on the number of threads. A recognition makes thousands
    /// of steps well under a millisecond each, so the helper threads spin for a moment before they go to sleep.
    /// </summary>
    internal static class Work
    {
        sealed class Job
        {
            public Action<int> Body;
            public int Count, Helpers, Next, Done;
            public Exception Error;
            public Buffers Buffers;

            public void Run()
            {
                for (int i; (i = Interlocked.Increment(ref Next) - 1) < Count;)
                {
                    try { Body(i); }
                    catch (Exception e) { Error = e; }
                    Interlocked.Increment(ref Done);
                }
            }
        }

        /// <summary>Multiplications below which a step stays on the calling thread.</summary>
        public const long MinWork = 200000;

        const int Spins = 200;

        static readonly object gate = new object();
        static int busy, helpers, sleeping;
        static volatile int version;
        static volatile Job current;

        [ThreadStatic] static int threads;

        /// <summary>Threads for the recognition running on this thread (set around each call).</summary>
        public static int Threads
        {
            get { return threads < 1 ? 1 : threads; }
            set { threads = value; }
        }

        /// <summary>Stops the recognition running on this thread (set around each call, looked at between the layers).</summary>
        [ThreadStatic] public static CancellationToken Cancellation;

        /// <summary>body(0) .. body(n - 1), in any order; serial inside another For and while the helpers are taken.</summary>
        public static void For(int n, Action<int> body)
        {
            int saved = threads;
            if (saved <= 1 || n <= 1 || Interlocked.CompareExchange(ref busy, 1, 0) != 0)
            {
                for (int i = 0; i < n; i++) body(i);
                return;
            }
            var job = new Job { Buffers = Buffers.Current, Body = body, Count = n, Helpers = Math.Min(saved, n) - 1 };
            threads = 1;
            try
            {
                for (; helpers < job.Helpers; helpers++)
                {
                    int index = helpers, seen = version;
                    new Thread(() => Help(index, seen)) { IsBackground = true, Name = "TinyAsr" }.Start();
                }
                current = job;
                lock (gate)
                {
                    version++;
                    if (sleeping > 0) Monitor.PulseAll(gate);
                }
                job.Run();
                for (int k = 0; Volatile.Read(ref job.Done) < n; k++)
                {
                    if (k < Spins) Thread.SpinWait(10);
                    else Thread.Yield();
                }
            }
            finally
            {
                current = null;
                threads = saved;
                Volatile.Write(ref busy, 0);
            }
            if (job.Error != null) ExceptionDispatchInfo.Capture(job.Error).Throw();
        }

        static void Help(int index, int seen)
        {
            while (true)
            {
                for (int k = 0; k < Spins && version == seen; k++) Thread.SpinWait(10);
                if (version == seen)
                    lock (gate)
                    {
                        sleeping++;
                        while (version == seen) Monitor.Wait(gate);
                        sleeping--;
                    }
                seen = version;
                var job = current;
                if (job == null || index >= job.Helpers) continue;
                Buffers.Current = job.Buffers;
                job.Run();
                Buffers.Current = null;
            }
        }
    }
}
