using System;
using System.Collections.Generic;
using System.Linq;

namespace TinyAsr
{
    /// <summary>
    /// Recognition of a recording fed in chunks. Pieces run from pause to pause (at most 20 s) and are decoded with full
    /// context; audio already decoded is dropped, so memory does not grow with the length. Not thread-safe.
    /// </summary>
    public sealed class Transcription
    {
        const int Fr = 640;             // a 40 ms frame, the unit of all cuts
        const int Second = 25;          // frames
        const int Cap = 20 * Second;    // longest piece
        const int LongPause = 75;       // silence that ends a sentence whatever the model says
        const int Ask = 6;              // silence after which the end-of-turn head is asked
        const int Tail = 12800;         // silence the model needs to write the last word, samples

        readonly Recognizer r;
        readonly Model m;
        readonly Language language;
        readonly int lang, beam;
        readonly Vad.State vad = new Vad.State();
        readonly List<bool> voiced = new List<bool>();      // per frame from `first` on

        float[] audio = new float[SamplesAtStart];          // from frame `first` on
        const int SamplesAtStart = 16000 * 10;
        int count, first, heard;                            // samples kept, frame of the first, samples the VAD has heard
        bool speaking, finished, sentenceEnded = true;
        int start, context, asked;                          // next piece: first frame, frames of left context
        double lastEnd;
        PhraseGraph phrases;

        /// <summary>Starts a recognition in one of the recognizer's languages.</summary>
        public Transcription(Recognizer recognizer, string language, int beam = Recognizer.DefaultBeam)
        {
            r = recognizer ?? throw new ArgumentNullException(nameof(recognizer));
            m = r.Model;
            lang = r.FindLanguage(language);
            this.language = m.Languages[lang];
            this.beam = Math.Max(1, beam);
        }

        /// <summary>Names and terms the beam search should prefer; null or none: no preference.</summary>
        /// <param name="list">Up to 64 phrases.</param>
        /// <param name="score">Bonus per token of a phrase (log-probability).</param>
        public void SetPhrases(IEnumerable<string> list, float score = 1.3f)
        {
            phrases = list == null ? null : m.BuildPhrases(lang, list, score);
        }

        /// <summary>Adds 16 kHz mono samples in -1..1.</summary>
        public void Push(float[] samples, int offset, int length)
        {
            if (samples == null) throw new ArgumentNullException(nameof(samples));
            if (offset < 0 || length < 0 || length > samples.Length - offset) throw new ArgumentOutOfRangeException(nameof(length));
            if (finished) throw new InvalidOperationException("the transcription is finished");
            Reserve(count + length);
            Array.Copy(samples, offset, audio, count, length);
            count += length;
        }

        /// <summary>No more audio will come: the rest can be decoded.</summary>
        public void Finish()
        {
            if (finished) return;
            finished = true;
            int pad = (Fr - count % Fr) % Fr;
            Reserve(count + pad);
            Array.Clear(audio, count, pad);
            count += pad;
        }

        /// <summary>The next words, or null when more audio is needed (after <see cref="Finish"/>: when all is decoded).</summary>
        public IReadOnlyList<Word> Read()
        {
            int saved = Work.Threads;
            Work.Threads = r.Threads;
            try { return Next(); }
            finally { Work.Threads = saved; }
        }

        /// <summary>All the words that can be decoded now.</summary>
        public IEnumerable<Word> ReadAll()
        {
            for (var p = Read(); p != null; p = Read())
                foreach (var w in p) yield return w;
        }

        #region Buffer and VAD

        void Reserve(int n)
        {
            if (n > audio.Length) Array.Resize(ref audio, Math.Max(n, audio.Length * 2));
        }

        int Frames => first + count / Fr;

        bool Voiced(int f) => f >= first && f - first < voiced.Count && voiced[f - first];

        /// <summary>Drops what no later piece can need, keeping 4 s before the next one.</summary>
        void Drop()
        {
            int keep = Math.Min(start - Math.Max(context, 4 * Second), heard / Fr);
            int n = Math.Min(keep - first, voiced.Count);
            if (n <= 0) return;
            count -= n * Fr;
            Array.Copy(audio, n * Fr, audio, 0, count);
            voiced.RemoveRange(0, n);
            first += n;
        }

        void HearTo(int to)
        {
            to = Math.Min(to, Frames);
            for (int f = first + voiced.Count; f < to; f++)
            {
                for (; heard + Vad.Chunk <= (f + 1) * Fr; heard += Vad.Chunk)
                {
                    float p = r.Vad.Next(vad, audio, heard - first * Fr);
                    speaking = p > m.VadOn || (speaking && p > m.VadOff);
                }
                voiced.Add(speaking);
            }
        }

        int SpeechFrom(int f)
        {
            for (; f < Frames; f++)
            {
                if (f >= first + voiced.Count) HearTo(f + 10 * Second);
                if (Voiced(f)) return f;
            }
            return -1;
        }

        /// <summary>
        /// Frames a..b as the model should hear them: silence before the first speech cut to 1 s, pauses over 1.6 s to
        /// 0.8 + 0.8 s. map: the frame each kept one came from.
        /// </summary>
        float[] Compress(int a, int b, int tail, out List<int> map)
        {
            map = new List<int>();
            bool lead = true;
            for (int i = a; i < b;)
            {
                if (Voiced(i))
                {
                    lead = false;
                    map.Add(i++);
                    continue;
                }
                int j = i;
                while (j < b && !Voiced(j)) j++;
                for (int k = i; k < j; k++)
                {
                    bool keep = lead && j < b ? j - k <= 25 : lead ? j - k <= 25 || k - i < 20 : j - i <= 40 || k - i < 20 || j - k <= 20;
                    if (keep) map.Add(k);
                }
                i = j;
            }
            var x = new float[map.Count * Fr + tail];
            for (int i = 0; i < map.Count; i++) Array.Copy(audio, (map[i] - first) * Fr, x, i * Fr, Fr);
            return x;
        }

        float[] Slice(int a, int b, int padFrames)
        {
            var x = new float[(b - a + padFrames) * Fr];
            Array.Copy(audio, (a - first) * Fr, x, 0, (b - a) * Fr);
            return x;
        }

        float? EndOfTurn(float[] x)
        {
            int te;
            var enc = m.Encode(x, lang, out te);
            return enc == null ? null : m.EndOfTurn(enc, te, lang);
        }

        #endregion

        List<Word> Next()
        {
            while (true)
            {
                int n = Frames, speech = SpeechFrom(start);
                if (speech < 0)
                {
                    if (!finished && context == 0)
                    {
                        start = n;
                        asked = 0;
                        Drop();
                    }
                    return null;
                }

                // the piece: up to a pause where the speaker has finished, 3 s of silence, or 20 s
                int cap = speech + Cap, b = speech, quiet = 0, te = 0;
                HearTo(cap + Ask + Second);
                bool turnEnded = false;
                float[] enc = null;             // what the end-of-turn head has read, decoded again below
                List<int> map = null;
                double heardTo = -1;
                while (b < n && b < cap && quiet < LongPause)
                {
                    quiet = Voiced(b) ? 0 : quiet + 1;
                    b++;
                    if (quiet != Ask || !m.HasHead) continue;
                    if (!finished && b + Ask + Second > n) return null;
                    if (b <= asked || Enumerable.Range(b, Math.Min(Ask, n - b)).Any(Voiced)) continue;
                    asked = b;
                    float? p;
                    if (context == 0)
                    {
                        var x = Compress(start, b, 0, out map);
                        enc = m.Encode(x, lang, out te);
                        p = enc == null ? null : m.EndOfTurn(enc, te, lang);
                    }
                    else p = EndOfTurn(Slice(Math.Max(start, b - 30 * Second), b, 0));
                    if (p > 0.5f)
                    {
                        if (enc != null) heardTo = b * 0.04;
                        b = Math.Min(b + Ask, n);
                        turnEnded = true;
                        break;
                    }
                    enc = null;
                }
                bool end = turnEnded || quiet >= LongPause;
                if (!finished && ((!end && b < cap) || b + Second > n)) return null;
                bool cut = !end && b >= cap && (b < n || !finished);        // more speech may follow
                bool last = !end && finished && b >= n;                     // the audio ends inside the sentence

                if (enc == null) enc = m.Encode(Compress(Math.Max(first, start - context), b, Tail, out map), lang, out te);
                var tokens = enc == null ? new List<Token>() : m.Search(enc, te, lang, beam, phrases);
                for (int i = 0; i < tokens.Count; i++)
                {
                    var k = tokens[i];
                    k.Frame = map[Math.Min(k.Frame, map.Count - 1)];
                    tokens[i] = k;
                }
                // without the words of the left context
                var ws = Words.FromTokens(m.Pieces, tokens).Where(w => w.First >= start * 0.04 - 0.02).ToList();
                if (heardTo >= 0 && ws.Count > 0) Words.HeardUntil(ws[ws.Count - 1], heardTo);

                int next = b, nextContext = 0;
                if (!cut || ws.Count < 2)
                {
                    var w = ws.LastOrDefault();
                    if (w != null && end)
                    {
                        if (!Words.EndsSentence(w.Text, language)) w.Text = Words.TrimTrail(w.Text, language) + language.FullStop;
                    }
                    else if (w != null && last && Words.IsOpen(w.Text, language))
                    {
                        float? p = EndOfTurn(Slice(Math.Max(start, b - 30 * Second), b, Ask - Math.Min(quiet, Ask)));
                        if (p != null) w.Text = Words.Close(w.Text, p > 0.5f, language);
                    }
                }
                else
                {
                    // cut at the last sentence end, else at the longest pause; the rest goes with the next piece
                    int j = ws.FindLastIndex(ws.Count - 2, w => Words.EndsSentence(w.Text, language));
                    nextContext = Second;
                    if (j < 0)
                    {
                        j = ws.Count - 2;
                        double longest = 0;
                        for (int i = 0; i + 1 < ws.Count; i++)
                            if (ws[i + 1].First - ws[i].Last > longest)
                            {
                                longest = ws[i + 1].First - ws[i].Last;
                                j = i;
                            }
                        nextContext = 4 * Second;
                    }
                    next = (int)((ws[j].Last + ws[j + 1].First) / 2 / 0.04 + 0.5);
                    ws.RemoveRange(j + 1, ws.Count - j - 1);
                }

                List<Word> result = null;
                if (ws.Count > 0)
                {
                    bool ended = Words.EndsSentence(ws[ws.Count - 1].Text, language);
                    if (sentenceEnded) ws[0].Text = Words.Capitalize(ws[0].Text);
                    sentenceEnded = ended;
                    result = Words.Timed(Words.BalanceQuotes(ws), lastEnd, f => f >= first && f - first < voiced.Count ? voiced[(int)(f - first)] : (bool?)null, language);
                    if (result.Count > 0) lastEnd = result[result.Count - 1].End;
                }
                start = Math.Max(next, start + 1);
                context = nextContext;
                asked = 0;
                Drop();
                if (result != null) return result;
            }
        }
    }
}
