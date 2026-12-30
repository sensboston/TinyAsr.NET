using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using TinyAsr;

/// <summary>
/// AsrCheck model vad threads cases [exact]: recognizes every line "file, language, beam, phrases separated by ;" of a
/// tab-separated list and prints the file, the beam, milliseconds and the words with their times.
/// </summary>
static class Program
{
    static void Main(string[] a)
    {
        Console.OutputEncoding = new UTF8Encoding(false);
        var sw = Stopwatch.StartNew();
        var r = Recognizer.Load(a[0], a[1], a.Contains("exact"));
        long load = sw.ElapsedMilliseconds;
        r.Threads = int.Parse(a[2]);
        var cases = File.ReadAllLines(a[3]).Where(l => l.Length > 0).Select(l => l.Split('\t')).ToArray();
        r.Transcribe(ReadWav(cases[0][0] + ".wav"), cases[0][1], int.Parse(cases[0][2]));     // warm up: JIT, lazy weights
        double total = 0, audio = 0;
        foreach (var c in cases)
        {
            var pcm = ReadWav(c[0] + ".wav");
            var t = new Transcription(r, c[1], int.Parse(c[2]));
            if (c[3].Length > 0) t.SetPhrases(c[3].Split(';'));
            sw.Restart();
            t.Push(pcm, 0, pcm.Length);
            t.Finish();
            var ws = t.ReadAll().ToArray();
            total += sw.Elapsed.TotalMilliseconds;
            audio += pcm.Length / 16.0;
            Console.Write(c[0] + "\t" + c[2] + "\t" + sw.ElapsedMilliseconds + "\t" + string.Join(" ", ws.Select(w => (w.Joined ? "~" : "") + w.Text + "|" + F(w.Start) + "|" + F(w.End))) + "\n");
        }
        Console.Error.WriteLine("load " + load + " ms, " + total.ToString("F0") + " ms for " + (audio / 1000).ToString("F1") + " s of audio, "
            + (audio / total).ToString("F1") + "x, peak " + Process.GetCurrentProcess().PeakWorkingSet64 / 1048576 + " MB, GC " + GC.CollectionCount(0) + "/" + GC.CollectionCount(2));
    }

    static string F(float v) => v.ToString("F2", CultureInfo.InvariantCulture);

    static float[] ReadWav(string path)
    {
        var b = File.ReadAllBytes(path);
        int p = 12;
        while (Encoding.ASCII.GetString(b, p, 4) != "data") p += 8 + BitConverter.ToInt32(b, p + 4);
        var x = new float[BitConverter.ToInt32(b, p + 4) / 2];
        for (int i = 0; i < x.Length; i++) x[i] = BitConverter.ToInt16(b, p + 8 + 2 * i) / 32768f;
        return x;
    }
}
