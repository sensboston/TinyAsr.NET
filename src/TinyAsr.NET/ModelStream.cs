using System;
using System.Collections.Generic;

namespace TinyAsr
{
    internal sealed unsafe partial class Model
    {
        /// <summary>
        /// Greedy recognition of audio as it arrives, a chunk of the encoder at a time. Memory does not grow with the length.
        /// </summary>
        public sealed class Stream
        {
            readonly Model m;
            readonly int lang, window, step;            // feature frames a chunk reads, and moves on by
            readonly EncoderStream encoder;
            readonly Decoding[] dec;
            float[] audio = new float[8000], feats = new float[0];
            int samples, firstSample;                   // kept audio
            int frames, firstFrame;                     // features computed so far; the first one kept
            int chunks, skip, run;
            bool finished;

            public Stream(Model m, int lang)
            {
                this.m = m;
                this.lang = lang;
                window = 2 * m.Chunk + 13;
                step = 2 * m.Chunk;
                encoder = m.encoder.Stream(m.Chunk, m.left);
                dec = new[] { m.Start(lang) };
            }

            /// <summary>Adds audio; the tokens of the chunks it completes.</summary>
            public List<Token> Push(float[] x, int from, int n)
            {
                if (samples + n > audio.Length) Array.Resize(ref audio, Math.Max(samples + n, audio.Length * 2));
                Array.Copy(x, from, audio, samples, n);
                samples += n;

                int all = firstSample + samples, ready = finished ? Fbank.NumFrames(all) : Fbank.NumReady(all);
                if (ready > frames)
                {
                    var f = Fbank.Compute(audio, samples, firstSample, frames, ready - frames);
                    int had = feats.Length;
                    Array.Resize(ref feats, had + f.Length);
                    Array.Copy(f, 0, feats, had, f.Length);
                    frames = ready;
                }
                var tokens = new List<Token>();
                for (; chunks * step + window <= frames; chunks++)
                {
                    var f = new float[window * Fbank.Bins];
                    Array.Copy(feats, (chunks * step - firstFrame) * Fbank.Bins, f, 0, f.Length);
                    int te;
                    var enc = encoder.Next(f, m.languageVectors[lang], out te);
                    tokens.AddRange(m.Greedy(enc, te, lang, dec, chunks * (m.Chunk / 2), ref skip, ref run));
                }

                // only what later chunks and features read
                int drop = Math.Min(chunks * step, frames) - firstFrame;
                if (drop > 0)
                {
                    var rest = new float[feats.Length - drop * Fbank.Bins];
                    Array.Copy(feats, drop * Fbank.Bins, rest, 0, rest.Length);
                    feats = rest;
                    firstFrame += drop;
                }
                int cut = Math.Min(Fbank.FirstSample(frames) - firstSample, samples);
                if (cut > 0)
                {
                    samples -= cut;
                    Array.Copy(audio, cut, audio, 0, samples);
                    firstSample += cut;
                }
                return tokens;
            }

            /// <summary>The end of the audio: silence brings the last of it through.</summary>
            public List<Token> Finish()
            {
                var silence = new float[Math.Max(window * 160, 16000)];
                var tokens = Push(silence, 0, silence.Length);
                finished = true;
                tokens.AddRange(Push(silence, 0, 0));
                return tokens;
            }
        }
    }
}
