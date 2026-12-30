using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;

namespace TinyAsr
{
    /// <summary>
    /// Recognition of someone speaking now: words show up while they are said and may change until their sentence is over.
    /// A quick pass writes the first draft; the open sentence is decoded again with its full context several times a second,
    /// as often as the CPU allows. Not thread-safe.
    /// </summary>
    public sealed class LiveTranscription
    {
        const int Fr = 640;                 // a 40 ms frame, the unit of all cuts
        const int Rate = Recognizer.SampleRate;
        const int Context = 4 * Rate;       // audio before the open sentence kept for decoding
        const int Pause = 8;                // frames of silence that count as a pause
        const int Ask = 6;                  // frames of silence after which the end-of-turn head is asked
        const int Refresh = 5120;           // samples between two decodings while there is speech
        const int Onset = 5;                // frames of speech the first decoding of a sound waits for
        const int Heard = 10;               // frames of speech behind words that outlive a decoding without any
        const double Sure = 1.5;            // audio (s) after a sentence end before the sentence is final
        const int Longest = 20 * Rate;      // decoded audio after which the sentence is cut at a pause
        const int Tail = 12800;             // silence the model needs to write the last word
        // the share of the time the quick pass may take before it is given up
#if NET8_0_OR_GREATER
        const double StreamShare = 0.55, Spacing = 1;
#else
        const double StreamShare = 0.25, Spacing = 1.5;     // without integer kernels short chunks are costly, and full decodings need the time more
#endif

        readonly Recognizer r;
        readonly Model m;
        readonly Language language;
        readonly int lang, beam;
        readonly bool lowCpu;
        readonly Model.Stream stream;
        readonly Vad.State vad = new Vad.State();
        readonly Stopwatch watch = Stopwatch.StartNew();
        internal Func<double> Clock;        // seconds, for tests
        PhraseGraph phrases;

        float[] pending = new float[Fr];
        int pendingCount;
        float[] audio = new float[10 * Rate];                   // kept audio, whole frames
        int count;
        readonly List<bool> voiced = new List<bool>();          // the VAD flags of its frames
        long first, pos;                                        // sample of audio[0]; samples received
        readonly float[] vadBuffer = new float[Vad.Chunk + Fr];
        int vadCount;
        bool speaking;

        List<Token> streamTokens = new List<Token>();
        bool streamOff;                                         // the device is too slow for both passes
        double streamTime;
        long streamAudio;
        int seenTokens;                                         // of the stream at the last decoding

        List<Draft> open = new List<Draft>(), sure = new List<Draft>();     // sure: written by two decodings in a row
        List<KeyValuePair<double, string>> ends = new List<KeyValuePair<double, string>>(), endsBefore = new List<KeyValuePair<double, string>>();
        List<KeyValuePair<double, string>> lastFinal = new List<KeyValuePair<double, string>>();
        long openStart, decodedTo, turnStart;
        int contextLength, decodedLength, heardSpeech, quiet;
        double gap, lastEnd;
        bool dirty, spoke, turnEnded, unfinished, sentenceEnded = true, finished, changed;
        string shown = "";
        readonly Queue<IReadOnlyList<Word>> ready = new Queue<IReadOnlyList<Word>>();

        /// <summary>Starts a recognition.</summary>
        /// <param name="recognizer">The loaded model.</param>
        /// <param name="language">One of the recognizer's languages (see <see cref="LanguageDetector"/> to find it out).</param>
        /// <param name="beam">Beam width of the decodings with full context; 1 is greedy search.</param>
        /// <param name="lowCpu">Decode less often, to spend less CPU and battery.</param>
        public LiveTranscription(Recognizer recognizer, string language, int beam = Recognizer.DefaultBeam, bool lowCpu = false)
        {
            r = recognizer ?? throw new ArgumentNullException(nameof(recognizer));
            m = r.Model;
            lang = r.FindLanguage(language);
            this.language = m.Languages[lang];
            this.beam = Math.Max(1, beam);
            this.lowCpu = lowCpu;
            stream = new Model.Stream(m, lang);
            Clock = () => watch.Elapsed.TotalSeconds;
        }

        /// <summary>Code of the language.</summary>
        public string Language => language.Code;

        /// <summary>The words after the final ones, as they look now; they may still change.</summary>
        public IReadOnlyList<Word> Open { get; private set; } = new Word[0];

        /// <summary>The next words that will not change any more (usually a sentence), or null when there are none yet.</summary>
        public IReadOnlyList<Word> Read() => ready.Count > 0 ? ready.Dequeue() : null;

        /// <summary>Names and terms the beam search should prefer; null or none: no preference.</summary>
        /// <param name="list">Up to 64 phrases.</param>
        /// <param name="score">Bonus per token of a phrase (log-probability).</param>
        public void SetPhrases(IEnumerable<string> list, float score = 1.3f)
        {
            phrases = list == null ? null : m.BuildPhrases(lang, list, score);
        }

        /// <summary>Adds 16 kHz mono samples in -1..1, best in pieces of 0.1 s or less. True if the text has changed.</summary>
        public bool Push(float[] samples, int offset, int length)
        {
            if (samples == null) throw new ArgumentNullException(nameof(samples));
            if (offset < 0 || length < 0 || length > samples.Length - offset) throw new ArgumentOutOfRangeException(nameof(length));
            if (finished) throw new InvalidOperationException("the transcription is finished");
            return Run(() =>
            {
                while (length > 0)
                {
                    int n = Math.Min(length, Fr - pendingCount);
                    Array.Copy(samples, offset, pending, pendingCount, n);
                    offset += n;
                    length -= n;
                    pendingCount += n;
                    if (pendingCount == Fr) Frame();
                }
            });
        }

        /// <summary>The end of the audio: all the words become final. True if the text has changed.</summary>
        public bool Finish()
        {
            if (finished) return false;
            return Run(() =>
            {
                if (pendingCount > 0) Frame();
                finished = true;
                if (!streamOff) stream.Finish();
                Decode(true);
                CloseLast();
                Freeze(open.Count, pos, 0);
                streamTokens.Clear();
                Show();
            });
        }

        bool Run(Action a)
        {
            int saved = Work.Threads;
            Work.Threads = r.Threads;
            changed = false;
            try { a(); }
            finally { Work.Threads = saved; }
            return changed;
        }

        #region Audio

        static double Seconds(long samples) => samples / (double)Rate;

        bool Voiced(int i) => i >= 0 && i < voiced.Count && voiced[i];

        /// <summary>Drops the audio and the stream's tokens that no decoding needs any more.</summary>
        void Trim()
        {
            long keep = Math.Max(0, openStart - Context);
            int n = (int)Math.Min(Math.Max(0, (keep - first) / Fr), count / Fr);
            count -= n * Fr;
            Array.Copy(audio, n * Fr, audio, 0, count);
            voiced.RemoveRange(0, Math.Min(n, voiced.Count));
            first += n * Fr;
            // up to the start of a word, so that the words after it stay the same
            int i = streamTokens.FindIndex(t => (long)t.Frame * Fr >= keep);
            while (i > 0 && !Words.StartsWord(m.Pieces[streamTokens[i].Id])) i--;
            if (i <= 0) return;
            streamTokens.RemoveRange(0, i);
            seenTokens = Math.Max(0, seenTokens - i);
        }

        /// <summary>The audio from sample `from` on, followed by silence.</summary>
        float[] Slice(long from, int silence)
        {
            int at = (int)Math.Min(Math.Max(0, from - first), count);
            var x = new float[count - at + silence];
            Array.Copy(audio, at, x, 0, count - at);
            return x;
        }

        float? EndOfTurn(int silence)
        {
            long from = Math.Max(Math.Max(first, turnStart), pos - (lowCpu ? 10 : 30) * Rate);
            if (!m.HasHead) return null;
            int te;
            var enc = m.Encode(Slice(from, silence), lang, out te);
            return enc == null ? null : m.EndOfTurn(enc, te, lang);
        }

        /// <summary>The next 40 ms.</summary>
        void Frame()
        {
            int n = pendingCount;
            Array.Clear(pending, n, Fr - n);
            pendingCount = 0;
            if (count + Fr > audio.Length) Array.Resize(ref audio, audio.Length * 2);
            Array.Copy(pending, 0, audio, count, Fr);
            count += Fr;
            pos += Fr;
            if (!streamOff)
            {
                double t0 = Clock();
                streamTokens.AddRange(stream.Push(pending, 0, n));
                streamTime += Clock() - t0;
                streamAudio += Fr;
                if (streamAudio >= Rate && streamTime / Seconds(streamAudio) > StreamShare) StopStream();
            }
            Array.Copy(pending, 0, vadBuffer, vadCount, Fr);
            vadCount += Fr;
            while (vadCount >= Vad.Chunk)
            {
                float p = r.Vad.Next(vad, vadBuffer, 0);
                vadCount -= Vad.Chunk;
                Array.Copy(vadBuffer, Vad.Chunk, vadBuffer, 0, vadCount);
                speaking = p > m.VadOn || (speaking && p > m.VadOff);
            }
            bool voice = speaking;
            if (voice)
            {
                spoke = true;
                turnEnded = unfinished = false;
            }
            else if (spoke) Silence();
            quiet = voice ? 0 : quiet + 1;
            voiced.Add(voice);
            if (voice || streamTokens.Count > seenTokens) dirty = true;

            bool onset = voice && Enumerable.Range(Math.Max(0, voiced.Count - Onset), Math.Min(Onset, voiced.Count)).Any(i => !voiced[i]);
            if (dirty && !onset && pos - decodedTo >= gap && (quiet >= Pause || pos - decodedTo >= (lowCpu ? 2 * Refresh : Refresh))) Decode(false);
            Show();
        }

        void StopStream()
        {
            streamOff = true;
            streamTokens.Clear();
        }

        /// <summary>
        /// A silent frame after speech. The end-of-turn head is asked at 0.24 s; the sentence is closed at 0.48 s, so the
        /// last word is heard in full. After a "no" the head is asked again then. 3 s of silence end the sentence anyway
        /// (1.6 s without the head).
        /// </summary>
        void Silence()
        {
            int q = ++quiet;
            if (m.HasHead && !lowCpu && q == Ask)
            {
                float? p = EndOfTurn(0);
                if (p > 0.5f) turnEnded = true;
                else if (p != null) unfinished = true;
            }
            else if (m.HasHead && q == 2 * Ask)
            {
                bool end = turnEnded;
                if (!end)
                {
                    double t0 = Clock();
                    float? p = EndOfTurn(0);
                    if (lowCpu) gap += 3 * (Clock() - t0) * Rate;
                    end = p > 0.5f;
                    if (p != null) unfinished = !end;
                }
                turnEnded = false;
                if (end) EndSentence();
            }
            else if (q == (m.HasHead ? 75 : 40)) EndSentence();
            quiet = q - 1;
        }

        #endregion

        #region Text

        List<Word> Timed(IEnumerable<Draft> ws, double from)
        {
            long f0 = first / Fr;
            return Words.Timed(ws.ToList(), from, f => f >= f0 && f - f0 < voiced.Count ? voiced[(int)(f - f0)] : (bool?)null, language);
        }

        List<Draft> StreamWords() => Words.FromTokens(m.Pieces, streamTokens);

        /// <summary>The stream's words after the open ones.</summary>
        List<Draft> Rest()
        {
            double o0 = Seconds(openStart), after = open.Count > 0 ? open[open.Count - 1].Last + 0.04 : o0;
            return StreamWords().Where(w => w.First >= after && w.First >= o0).ToList();
        }

        void Show()
        {
            var rest = Rest();
            // the two passes time a word a little differently: the stream's copies of the last words go
            double end = 0;
            var last = new List<string>();
            if (open.Count > 0)
            {
                end = open[open.Count - 1].Last;
                last = open.Skip(open.Count - 3).Select(w => Words.Normalize(w.Text)).ToList();
            }
            else if (lastFinal.Count > 0)
            {
                end = lastFinal[lastFinal.Count - 1].Key;
                last = lastFinal.Select(w => w.Value).ToList();
            }
            int k = 0;
            for (int j = 0; last.Count > 0 && k < rest.Count && rest[k].First < end + 0.8; k++)
            {
                string t = Words.Normalize(rest[k].Text);
                int i = last.FindIndex(j, w => w == t || (w.Length > 0 && Words.CodePoints(t).Count() >= 2
                    && (w.StartsWith(t, StringComparison.Ordinal) || t.StartsWith(w, StringComparison.Ordinal))));
                if (i < 0) break;
                j = i + 1;
            }
            rest.RemoveRange(0, k);

            var words = Timed(open.Select((w, i) => i == 0 && sentenceEnded ? w.With(Words.Capitalize(w.Text)) : w), lastEnd);
            if (open.Count == 0 && sentenceEnded)
            {
                int i = rest.FindIndex(w => Words.CodePoints(w.Text).Any(Words.IsSpoken));
                if (i >= 0) rest[i].Text = Words.Capitalize(rest[i].Text);
            }
            int own = words.Count;
            words.AddRange(Timed(rest, own > 0 ? words[own - 1].End : lastEnd));
            // a pause inside a sentence
            if (unfinished && words.Count > 0 && Words.IsOpen(words[words.Count - 1].Text, language))
            {
                var w = words[words.Count - 1];
                words[words.Count - 1] = new Word(Words.Close(w.Text, false, language), w.Start, w.End, w.Joined);
            }
            string key = string.Join(" ", words.Take(own).Select(w => w.Text)) + "\0" + string.Join(" ", words.Skip(own).Select(w => w.Text));
            if (key == shown) return;
            shown = key;
            Open = words;
            changed = true;
        }

        static bool Near(Draft w, List<Draft> list)
        {
            string t = Words.Normalize(w.Text);
            return list.Any(o => Math.Abs(o.Last - w.Last) < 0.5 && Words.Normalize(o.Text) == t);
        }

        /// <summary>Decodes the open sentence with its full context.</summary>
        void Decode(bool last)
        {
            int a = (int)((Math.Max(first, openStart - contextLength) - first) / Fr), b = (int)((pos - first) / Fr);
            if (pos - openStart < Rate / 5) return;
            var map = Words.Audible(a, b, Voiced);
            decodedLength = map.Count * Fr;
            if (map.Count == 0) return;
            var x = new float[map.Count * Fr + Tail];
            for (int i = 0; i < map.Count; i++) Array.Copy(audio, map[i] * Fr, x, i * Fr, Fr);

            double t0 = Clock();
            int te;
            var enc = m.Encode(x, lang, out te);
            var tokens = enc == null ? new List<Token>() : m.Search(enc, te, lang, lowCpu && !last ? 1 : beam, phrases);
            double time = Clock() - t0;
            if (!streamOff && x.Length >= Rate && time / Seconds(x.Length) > 0.45) StopStream();
            gap = Spacing * (streamOff ? 1.5 : lowCpu ? 3 : 2) * time * Rate;       // so that decoding keeps up with the speech

            int f0 = (int)(first / Fr);
            for (int i = 0; i < tokens.Count; i++)
            {
                var k = tokens[i];
                k.Frame = f0 + map[Math.Min(k.Frame, map.Count - 1)];
                tokens[i] = k;
            }
            // without the words of the left context
            var now = Words.FromTokens(m.Pieces, tokens).Where(w => w.First >= Seconds(openStart) - 0.02).ToList();
            var before = open;
            bool wrote = now.Count > 0;
            if (now.Count < before.Count)
            {
                // words that two decodings in a row wrote are not taken away by one that begins later; all stay when it
                // writes nothing at all, which happens on some short sentences
                double from = wrote ? now[0].First - 0.1 : double.PositiveInfinity;
                now.InsertRange(0, before.Where(w => w.Last < from && (Near(w, sure) || (!wrote && heardSpeech >= Heard))).ToList());
            }
            if (wrote) heardSpeech = Enumerable.Range(a, b - a).Count(Voiced);
            sure = now.Where(w => Near(w, before)).ToList();
            endsBefore = ends;
            ends = now.Where(w => Words.EndsSentence(w.Text, language)).Select(Mark).ToList();
            open = now;
            decodedTo = pos;
            dirty = false;
            seenTokens = streamTokens.Count;
            Commit();
        }

        static KeyValuePair<double, string> Mark(Draft w) => new KeyValuePair<double, string>(w.Last, Words.Normalize(w.Text));

        /// <summary>Makes a sentence final once the next one has begun.</summary>
        void Commit()
        {
            Func<int, long> between = i => (long)Math.Round((open[i].Last + open[i + 1].First) / 2 * Rate, MidpointRounding.AwayFromZero);
            int j = open.Count < 2 ? -1 : open.FindLastIndex(open.Count - 2, w => Words.EndsSentence(w.Text, language));
            if (j >= 0)
            {
                // the decoding before must have ended the sentence there too, as more audio may show it to go on
                var e = Mark(open[j]);
                if (Seconds(decodedTo) - e.Key >= Sure && endsBefore.Any(o => Math.Abs(o.Key - e.Key) < 0.12 && o.Value == e.Value)) Freeze(j + 1, between(j), Rate);
                return;
            }
            if (decodedLength <= Longest || open.Count < 2) return;
            j = Words.LongestPause(open);
            if (j >= 0) Freeze(j + 1, between(j), Context);
        }

        /// <summary>The first n open words become final; the rest starts at the sample `cut`, decoded with `context` samples before it.</summary>
        void Freeze(int n, long cut, int context)
        {
            if (n == 0) return;
            var ws = open.Take(n).Select((w, i) => w.With(i == 0 && sentenceEnded ? Words.Capitalize(w.Text) : w.Text)).ToList();
            var words = Timed(Words.BalanceQuotes(ws), lastEnd);
            if (words.Count > 0)
            {
                lastEnd = words[words.Count - 1].End;
                ready.Enqueue(words);
                changed = true;
            }
            sentenceEnded = Words.EndsSentence(open[n - 1].Text, language);
            lastFinal = open.Take(n).Skip(n - 3).Select(Mark).ToList();
            open.RemoveRange(0, n);
            openStart = (long)Math.Round(cut / (double)Fr, MidpointRounding.AwayFromZero) * Fr;
            contextLength = context;
            Trim();
        }

        /// <summary>The speaker has finished: the open words become final, with a full stop if the model wrote no mark.</summary>
        void EndSentence()
        {
            double silence = Seconds(pos - quiet * Fr);
            if (dirty || decodedTo < pos - Fr) Decode(true);
            open.AddRange(Rest().Where(w => w.First < silence + 0.5));
            spoke = unfinished = false;
            turnStart = pos;
            if (open.Count == 0)
            {
                // a noise: decoded again with the next sentence it would only make up words
                openStart = pos - Fr;
                contextLength = 0;
                Trim();
                return;
            }
            var last = open[open.Count - 1];
            if (!Words.EndsSentence(last.Text, language)) open[open.Count - 1] = last.With(Words.TrimTrail(last.Text, language) + language.FullStop);
            Freeze(open.Count, pos - Fr, 0);
        }

        /// <summary>The audio ends inside a sentence: a full stop if the speaker had finished, else "...".</summary>
        void CloseLast()
        {
            if (open.Count == 0 || !Words.IsOpen(open[open.Count - 1].Text, language)) return;
            float? p = EndOfTurn((Ask - Math.Min(quiet, Ask)) * Fr);
            var last = open[open.Count - 1];
            if (p != null) open[open.Count - 1] = last.With(Words.Close(last.Text, p > 0.5f, language));
        }

        #endregion
    }
}
