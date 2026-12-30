using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

namespace TinyAsr
{
    /// <summary>A recognized token: vocabulary id, 40 ms frame, log-probability.</summary>
    internal struct Token
    {
        public int Id, Frame;
        public float LogP;
    }

    internal sealed class Language
    {
        public string Code, Own = "", Ends = "", Trim = "";
        public string FullStop = ".", OpenQuote, CloseQuote;
        public bool Latin;                  // written in Latin letters
        public Units Units;                 // what a word is cut into
    }

    internal enum Units
    {
        Word,
        Character,          // of a script written without spaces
        KhmerSyllable
    }

    /// <summary>The recognizer: encoder, stateless + LSTM decoder, joiner, optional duration and end-of-turn heads.</summary>
    internal sealed unsafe partial class Model
    {
        const int MaxZeroDuration = 5;      // tokens in a row that may stay on one frame
        const int MaxSymbols = 3;           // tokens per frame without a duration head (greedy)
        const int HeadFrames = 50;

        readonly Encoder encoder;
        readonly float[][] languageVectors, languageDecoder;
        readonly float[] embedding, decConv;
        readonly int decDim, context, taps;     // taps: of the decoder's convolution
        readonly SecondConv second;             // null: the decoder has one convolution
        readonly int left;                      // frames at 50 Hz a stream looks back at
        readonly Linear joinEnc, joinDec, duration;
        readonly Linear[] joinOut, joinOutWide;
        readonly int[][] outIds;

        readonly Linear lstmIn, lstmRec, lstmProj;
        readonly float lstmGate;

        readonly Linear headE, headAtt, headD, headOut0, headOut2;
        readonly float[] headPos;

        public readonly string[] Pieces;
        public readonly Language[] Languages;
        public readonly float VadOn = 0.5f, VadOff = 0.35f;
        /// <summary>Frames at 50 Hz a stream decodes at a time.</summary>
        public readonly int Chunk;
        public bool HasHead => headE != null;

        #region Loading

        public Model(ModelFile w)
        {
            Pieces = w.Pieces;
            context = w.Setting("context", 1, 16);
            Chunk = w.Setting("chunk", 1, 512);
            left = w.Setting("left_context", 0, 1024);
            encoder = Encoder.Load(w);
            int n = w.Setting("n_langs", 1, 256);
            Languages = ReadLanguages(w, n);
            languageVectors = Rows(w.Floats(w.Get("lang_embed.weight")), n, encoder.InputDim);

            var emb = w.Get("decoder.embedding.weight");
            decDim = ModelFile.Columns(emb);
            if (emb.Dims.Length < 2 || decDim == 0 || decDim % 4 != 0) throw ModelFile.BadShape("decoder.embedding");
            embedding = w.Floats(emb);
            int k2;
            if (w.Settings.TryGetValue("dec_conv2_k", out k2) && k2 > 1)
            {
                second = new SecondConv(w, w.Setting("dec_conv2_k", 0, context), decDim);
                taps = context - second.K + 1;
            }
            else taps = context;
            decConv = PackDecoderConv(w.Vec("decoder.conv.weight", decDim * 4 * taps));
            if (w.Has("lang_dec.weight")) languageDecoder = Rows(w.Floats(w.Get("lang_dec.weight")), n, decDim);

            joinEnc = w.Linear("joiner.encoder_proj", true, 0, encoder.OutputDim).Widened();
            joinDec = w.Linear("joiner.decoder_proj", true, joinEnc.N, decDim).Widened();
            if (w.Has("joiner.duration_linear.weight"))
            {
                duration = w.Linear("joiner.duration_linear", true, 0, joinEnc.N).Widened();
                if (duration.N < 2) throw ModelFile.BadShape("joiner.duration_linear");
            }
            joinOut = new Linear[n];
            joinOutWide = new Linear[n];
            outIds = new int[n][];
            ReadOutputs(w, n, emb.Dims[0]);

            if (w.Has("decoder.lstm.weight_ih_l0"))
            {
                var b = w.Floats(w.Get("decoder.lstm.bias_hh_l0"));
                int hidden = b.Length / 4;
                lstmIn = w.Matrix("decoder.lstm.weight_ih_l0", 4 * hidden, decDim, null);
                MathF32.Add(b, 0, w.Vec("decoder.lstm.bias_ih_l0", 4 * hidden), 0, b.Length);
                lstmIn.Bias = b;
                lstmIn = lstmIn.Widened();
                lstmRec = w.Matrix("decoder.lstm.weight_hh_l0", 4 * hidden, hidden, null).Widened();
                lstmProj = w.Matrix("decoder.lstm_proj.weight", decDim, hidden, null).Widened();
                lstmGate = w.Scalar("decoder.lstm_gate_m.g");
            }
            if (w.Has("eou_head.e.0.weight"))
            {
                headE = w.Linear("eou_head.e.0", true, 0, encoder.OutputDim);
                headD = w.Linear("eou_head.d.0", true, 0, decDim);
                headOut0 = w.Linear("eou_head.out.0", true, 0, 2 * headE.N + headD.N);
                headOut2 = w.Linear("eou_head.out.2", true, 0, headOut0.N);
                headAtt = w.Linear("eou_head.att", true, 1, headE.N);
                headPos = w.Vec("eou_head.pos", HeadFrames * headE.N);
            }
            string v;
            if (w.Text.TryGetValue("vad_on", out v))
            {
                VadOn = Probability(v);
                VadOff = VadOn * 0.7f;
            }
            if (w.Text.TryGetValue("vad_off", out v)) VadOff = Probability(v);
            if (VadOff > VadOn) throw new InvalidDataException("model file: bad VAD thresholds");
        }

        static float Probability(string s)
        {
            float v;
            if (!float.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out v) || !(v >= 0f && v <= 1f))
                throw new InvalidDataException("model file: bad VAD thresholds");
            return v;
        }

        static float[][] Rows(float[] v, int n, int d)
        {
            if (v.Length < n * d) throw ModelFile.BadShape("language vectors");
            var r = new float[n][];
            for (int k = 0; k < n; k++)
            {
                r[k] = new float[d];
                Array.Copy(v, k * d, r[k], 0, d);
            }
            return r;
        }

        static Language[] ReadLanguages(ModelFile w, int n)
        {
            var l = new Language[n];
            if (w.Text.Count == 0)
            {
                // files older than TZF3 name their languages by number
                string[] v2 = { "en", "ru", "uk", "es", "it", "pt", "uz", "fa", "km" };
                for (int k = 0; k < n; k++)
                {
                    string code = w.Settings.ContainsKey("lang.0") ? v2[w.Setting("lang." + k, 0, v2.Length - 1)]
                        : n == 3 ? v2[k] : n == 4 ? new[] { "en", "es", "it", "pt" }[k] : null;
                    if (code == null) throw new InvalidDataException("model file: unknown language set");
                    l[k] = new Language { Code = code, Own = code == "uk" ? "ґҐ" : "" };
                    if (code != "km") continue;
                    l[k].FullStop = "។";
                    l[k].OpenQuote = "“";
                    l[k].CloseQuote = "”";
                    l[k].Units = Units.KhmerSyllable;
                }
                return l;
            }
            for (int k = 0; k < n; k++)
            {
                string p = "lang." + k, v;
                if (!w.Text.TryGetValue(p, out v) || v.Length == 0) throw new InvalidDataException("model file: a language has no code");
                l[k] = new Language { Code = v };
                if (w.Text.TryGetValue(p + ".full_stop", out v) && v.Length > 0) l[k].FullStop = v.Substring(0, 1);
                int syllables;
                if (w.Settings.TryGetValue(p + ".syllables", out syllables) && syllables != 0) l[k].Units = Units.KhmerSyllable;
                if (w.Text.TryGetValue(p + ".units", out v))
                    l[k].Units = v == "char" ? Units.Character : v == "khmer" ? Units.KhmerSyllable : v == "word" ? Units.Word
                        : throw new InvalidDataException("model file: unknown units '" + v + "'");
                if (w.Text.TryGetValue(p + ".own", out v)) l[k].Own = v;
                if (w.Text.TryGetValue(p + ".ends", out v)) l[k].Ends = v;
                if (w.Text.TryGetValue(p + ".trim", out v)) l[k].Trim = v;
                if (w.Text.TryGetValue(p + ".quotes", out v) && v.Length >= 2)
                {
                    l[k].OpenQuote = v.Substring(0, 1);
                    l[k].CloseQuote = v.Substring(1, 1);
                }
            }
            return l;
        }

        /// <summary>To (group, tap, input, output of the group), so four outputs are computed at a time.</summary>
        float[] PackDecoderConv(float[] raw)
        {
            var r = new float[raw.Length];
            for (int o = 0; o < decDim; o++)
                for (int i = 0; i < 4; i++)
                    for (int k = 0; k < taps; k++)
                        r[(o / 4 * taps + k) * 16 + i * 4 + o % 4] = raw[(o * 4 + i) * taps + k];
            return r;
        }

        /// <summary>
        /// Each language writes the shared block, the first language's block (English, unless the file says otherwise)
        /// and its own, without the pieces that hold a letter only another language owns.
        /// </summary>
        void ReadOutputs(ModelFile w, int n, int embedded)
        {
            const string name = "joiner.output_linear.weight";
            var t = w.Get(name);
            int jd = joinEnc.N, vocab = t.Dims.Length == 0 ? 0 : t.Dims[0];
            int shared = w.Setting("shared", 0, 1 << 16), size = w.Setting("lang_size", 0, 1 << 16);
            if (vocab == 0 || ModelFile.Columns(t) != jd || shared + size == 0 || shared + n * size > vocab || vocab > embedded || vocab > Pieces.Length)
                throw ModelFile.BadShape(name);
            var bias = w.Vec("joiner.output_linear.bias", vocab);
            bool codes = t.Integer && t.Bits == 8 && t.Row == jd && t.Group == jd && jd % 16 == 0;
            float[] floats = codes ? null : w.Floats(t);
            int all;
            bool firstForAll = !w.Settings.TryGetValue("first_block_all", out all) || all != 0;
            for (int k = 0; k < n; k++)
            {
                var foreign = new HashSet<int>(Languages.SelectMany(l => Words.CodePoints(l.Own)));
                foreign.ExceptWith(Words.CodePoints(Languages[k].Own));
                var ids = Enumerable.Range(0, firstForAll || k == 0 ? shared + size : shared);
                if (k != 0) ids = ids.Concat(Enumerable.Range(shared + k * size, size));
                var list = (foreign.Count == 0 ? ids : ids.Where(i => !Words.CodePoints(Pieces[i]).Any(foreign.Contains))).ToArray();
                if (list.Length == 0 || list[0] != 0) throw ModelFile.BadShape(name);
                outIds[k] = list;
                // the script: of the language's own pieces or, without any, of the letters only it owns
                var own = size > 0 ? Enumerable.Range(shared + k * size, size) : list;
                Languages[k].Latin = Words.InLatin(size == 0 && Languages[k].Own.Length > 0 ? Languages[k].Own : string.Concat(own.Select(i => Pieces[i])));
                if (codes) joinOut[k] = Linear.FromCodes(list.Length, jd, jd, false, false, (j, p) => w.Code(t, list[j], p), (j, c) => w.ScaleOf(t, list[j], 0));
                else
                {
                    var rows = new float[list.Length * jd];
                    for (int j = 0; j < list.Length; j++) Array.Copy(floats, list[j] * jd, rows, j * jd, jd);
                    joinOut[k] = Linear.FromRows(rows, list.Length, jd);
                }
                joinOut[k].Bias = list.Select(i => bias[i]).ToArray();
            }
        }

        /// <summary>The output matrix of a language, widened to floats when the language is first used.</summary>
        Linear Output(int lang)
        {
            var l = joinOutWide[lang];
            if (l == null) joinOutWide[lang] = l = joinOut[lang].Widened();
            return l;
        }

        #endregion

        #region Decoder

        /// <summary>Decoder state after some text. The arrays are never changed once set, so copies share them.</summary>
        struct Decoding
        {
            public int[] Last;              // the last `context` tokens
            public float[] H, C, Out;       // LSTM state; the output projected for the joiner
        }

        sealed class Text
        {
            public Token Token;
            public Text Before;
            public int Count;
            public long Hash;

            public static bool Same(Text a, Text b)
            {
                for (; a != b; a = a.Before, b = b.Before)
                    if (a == null || b == null || a.Hash != b.Hash || a.Count != b.Count || a.Token.Id != b.Token.Id) return false;
                return true;
            }

            public static Text Add(Text t, Token k)
            {
                return new Text { Token = k, Before = t, Count = (t == null ? 0 : t.Count) + 1, Hash = unchecked((t == null ? 17 : t.Hash) * 1000003 + k.Id) };
            }

            public static List<Token> ToList(Text t)
            {
                var r = new List<Token>();
                for (; t != null; t = t.Before) r.Add(t.Token);
                r.Reverse();
                return r;
            }
        }

        sealed class Hypothesis
        {
            public Decoding Dec;
            public float LogP;
            public Text Text;
            public bool Pending;            // the last token is not in Dec yet
            public int Phrase;

            public Hypothesis Clone() => (Hypothesis)MemberwiseClone();
        }

        /// <summary>A second, gated convolution over the last K outputs of the first one.</summary>
        sealed class SecondConv
        {
            public readonly int K;
            readonly int dim;
            readonly float[] weight, bias;
            readonly Linear input, output;
            readonly float gate;

            public SecondConv(ModelFile w, int k, int dim)
            {
                K = k;
                this.dim = dim;
                if (dim % 2 != 0) throw ModelFile.BadShape("decoder.conv2");
                weight = w.Vec("decoder.conv2_dw.weight", dim * k);
                bias = w.Vec("decoder.conv2_dw.bias", dim);
                input = w.Linear("decoder.conv2_in", true, dim, dim).Widened();
                output = w.Linear("decoder.conv2_out", false, dim, dim / 2).Widened();
                gate = w.Scalar("decoder.conv2_gate.g");
            }

            /// <summary>rows: n x K x dim; the result (n x dim) is the last of the K rows plus the convolution.</summary>
            public float[] Apply(float[] rows, int n)
            {
                var x = new float[n * dim];
                for (int b = 0; b < n; b++)
                    for (int o = 0; o < dim; o++)
                    {
                        float a = bias[o];
                        for (int t = 0; t < K; t++) a += weight[o * K + t] * rows[(b * K + t) * dim + o];
                        x[b * dim + o] = a;
                    }
                var h = input.Apply(x, 0, n);
                int half = dim / 2;
                var mid = new float[n * half];
                for (int b = 0; b < n; b++)
                    for (int j = 0; j < half; j++)
                    {
                        float g = h[b * dim + half + j];
                        mid[b * half + j] = h[b * dim + j] * (g * MathF32.Sigmoid(g));
                    }
                var r = output.Apply(mid, 0, n);
                for (int b = 0; b < n; b++)
                    for (int o = 0; o < dim; o++) r[b * dim + o] = rows[(b * K + K - 1) * dim + o] + gate * r[b * dim + o];
                return r;
            }
        }

        /// <summary>
        /// The part without a state, for n texts given by their last tokens: embeddings through a grouped convolution and
        /// ReLU, in some models also through a second convolution.
        /// </summary>
        float[] Stateless(IList<int[]> last, int n)
        {
            int rows = second == null ? 1 : second.K;
            var y = new float[n * rows * decDim];
            for (int b = 0; b < n; b++)
                for (int r = 0; r < rows; r++) Convolve(last[b], r, y, (b * rows + r) * decDim);
            return second == null ? y : second.Apply(y, n);
        }

        void Convolve(int[] last, int from, float[] y, int at)
        {
            float* acc = stackalloc float[4];
            for (int g = 0; g < decDim / 4; g++)
            {
                acc[0] = acc[1] = acc[2] = acc[3] = 0f;
                for (int k = 0; k < taps; k++)
                {
                    int e = last[from + k] * decDim + g * 4, w = (g * taps + k) * 16;
                    for (int i = 0; i < 4; i++)
                    {
                        float x = embedding[e + i];
                        for (int l = 0; l < 4; l++) acc[l] += decConv[w + i * 4 + l] * x;
                    }
                }
                for (int l = 0; l < 4; l++) y[at + g * 4 + l] = Math.Max(acc[l], 0f);
            }
        }

        Decoding Start(int lang)
        {
            var d = new Decoding { Last = new int[context] };
            if (lstmIn != null)
            {
                d.H = new float[lstmRec.K];
                d.C = new float[lstmRec.K];
                // the LSTM was trained with a blank before the text
                Lstm.Step(lstmIn.Apply(embedding, 0, 1), lstmRec.Apply(d.H, 0, 1), 0, lstmRec.K, d.H, d.C);
            }
            var one = new[] { d };
            Project(one, 1, lang);
            return one[0];
        }

        /// <summary>Appends a token to each of the first n states; everything runs as one batch.</summary>
        void Advance(Decoding[] decs, int[] ids, int n, int lang)
        {
            if (n == 0) return;
            for (int b = 0; b < n; b++)
            {
                var last = new int[context];
                Array.Copy(decs[b].Last, 1, last, 0, context - 1);
                last[context - 1] = ids[b];
                decs[b].Last = last;
            }
            if (lstmIn != null)
            {
                int hn = lstmRec.K;
                float[] x = new float[n * decDim], h = new float[n * hn];
                for (int b = 0; b < n; b++)
                {
                    Array.Copy(embedding, ids[b] * decDim, x, b * decDim, decDim);
                    Array.Copy(decs[b].H, 0, h, b * hn, hn);
                }
                float[] gi = lstmIn.Apply(x, 0, n), gr = lstmRec.Apply(h, 0, n);
                for (int b = 0; b < n; b++)
                {
                    decs[b].H = new float[hn];
                    decs[b].C = (float[])decs[b].C.Clone();
                    Lstm.Step(gi, gr, b * 4 * hn, hn, decs[b].H, decs[b].C);
                }
            }
            Project(decs, n, lang);
        }

        void Project(Decoding[] decs, int n, int lang)
        {
            var y = Stateless(decs.Take(n).Select(d => d.Last).ToArray(), n);
            if (lstmIn != null)
            {
                int hn = lstmRec.K;
                var h = new float[n * hn];
                for (int b = 0; b < n; b++) Array.Copy(decs[b].H, 0, h, b * hn, hn);
                var p = lstmProj.Apply(h, 0, n);
                fixed (float* yp = y, pp = p) MathF32.Axpy(yp, lstmGate, pp, y.Length);
            }
            if (languageDecoder != null)
                for (int b = 0; b < n; b++) MathF32.Add(y, b * decDim, languageDecoder[lang], 0, decDim);
            var o = joinDec.Apply(y, 0, n);
            for (int b = 0; b < n; b++)
            {
                decs[b].Out = new float[joinDec.N];
                Array.Copy(o, b * joinDec.N, decs[b].Out, 0, joinDec.N);
            }
        }

        void AdvancePending(List<Hypothesis> list, int lang)
        {
            var p = list.Where(h => h.Pending).ToArray();
            var d = p.Select(h => h.Dec).ToArray();
            Advance(d, p.Select(h => h.Text.Token.Id).ToArray(), p.Length, lang);
            for (int i = 0; i < p.Length; i++)
            {
                p[i].Dec = d[i];
                p[i].Pending = false;
            }
        }

        float[] Joint(float[] ep, int frame, IList<Hypothesis> hyps)
        {
            int jd = joinEnc.N;
            var h = new float[hyps.Count * jd];
            for (int b = 0; b < hyps.Count; b++) JointRow(ep, frame, hyps[b].Dec.Out, h, b * jd);
            return h;
        }

        void JointRow(float[] ep, int frame, float[] dec, float[] h, int at)
        {
            fixed (float* e = ep, d = dec, o = h) MathF32.TanhSum(o + at, e + frame * joinEnc.N, d, joinEnc.N);
        }

        #endregion

        #region Search

        public float[] Encode(float[] audio, int lang, out int te)
        {
            te = 0;
            int t = Fbank.NumFrames(audio.Length);
            if (t < 16) return null;
            return encoder.Encode(Fbank.Compute(audio, t), t, languageVectors[lang], out te);
        }

        public List<Token> Search(float[] enc, int te, int lang, int beam, PhraseGraph phrases)
        {
            if (te == 0) return new List<Token>();
            if (beam <= 1) return Greedy(enc, te, lang);
            return duration != null ? BeamWithDurations(enc, te, lang, beam, phrases) : BeamPlain(enc, te, lang, beam, phrases);
        }

        static int ArgMax(float[] v, int from)
        {
            int a = from;
            for (int j = from; j < v.Length; j++) if (v[j] > v[a]) a = j;
            return a;
        }

        List<Token> Greedy(float[] enc, int te, int lang)
        {
            int skip = 0, run = 0;
            return Greedy(enc, te, lang, new[] { Start(lang) }, 0, ref skip, ref run);
        }

        /// <summary>
        /// Goes on from dec. frame0: number of the first frame; skip: frames to pass over, on return those of the next
        /// chunk; run: tokens written on one frame so far.
        /// </summary>
        List<Token> Greedy(float[] enc, int te, int lang, Decoding[] dec, int frame0, ref int skip, ref int run)
        {
            var toks = new List<Token>();
            var ep = joinEnc.Apply(enc, 0, te);
            var output = Output(lang);
            var ids = outIds[lang];
            var h = new float[joinEnc.N];
            int i = skip;
            while (i < te)
            {
                JointRow(ep, i, dec[0].Out, h, 0);
                var logit = output.Apply(h, 0, 1);
                int best = ArgMax(logit, 0), id = ids[best], step;
                if (id != 0)
                {
                    toks.Add(new Token { Id = id, Frame = frame0 + i, LogP = logit[best] - MathF32.LogSumExp(logit, 0, logit.Length, logit[best]) });
                    Advance(dec, new[] { id }, 1, lang);
                }
                if (duration == null) step = id == 0 ? 1 : 0;
                else step = ArgMax(duration.Apply(h, 0, 1), id == 0 ? 1 : 0);
                run = id != 0 && step == 0 ? run + 1 : 0;
                if (run >= (duration == null ? MaxSymbols : MaxZeroDuration))
                {
                    step = 1;
                    run = 0;
                }
                i += step;
            }
            skip = i - te;
            return toks;
        }

        static float LogAdd(float a, float b)
        {
            float hi = Math.Max(a, b), lo = Math.Min(a, b);
            return hi + (float)Math.Log(1f + MathF32.Exp(lo - hi));
        }

        /// <summary>Adds h to the list; hypotheses with the same text become one.</summary>
        static void Merge(List<Hypothesis> list, Hypothesis h)
        {
            foreach (var o in list)
                if (Text.Same(o.Text, h.Text))
                {
                    o.LogP = LogAdd(o.LogP, h.LogP);
                    return;
                }
            list.Add(h);
        }

        static List<Token> Best(List<Hypothesis> hyps, PhraseGraph phrases)
        {
            Hypothesis best = null;
            float top = 0f;
            foreach (var h in hyps)
            {
                float s = h.LogP - (phrases == null ? 0f : phrases.Unfinished(h.Phrase));
                if (best != null && s < top) continue;
                best = h;
                top = s;
            }
            return best == null ? new List<Token>() : Text.ToList(best.Text);
        }

        struct Candidate
        {
            public float Score, LogP;
            public int Hyp, Index, Step;
        }

        /// <summary>Keeps the best `size` candidates, best first; of equals the earlier stays ahead.</summary>
        static void Keep(List<Candidate> list, int size, Candidate c)
        {
            if (list.Count >= size && !(c.Score > list[list.Count - 1].Score)) return;
            int at = list.Count;
            while (at > 0 && c.Score > list[at - 1].Score) at--;
            list.Insert(at, c);
            if (list.Count > size) list.RemoveAt(size);
        }

        static Hypothesis Extend(Hypothesis h, float score, int id, int frame, float logp, PhraseGraph phrases)
        {
            var n = h.Clone();
            n.LogP = score;
            if (id == 0) return n;
            float delta;
            if (phrases != null) n.Phrase = phrases.Step(n.Phrase, id, out delta);
            n.Text = Text.Add(n.Text, new Token { Id = id, Frame = frame, LogP = logp });
            n.Pending = true;
            return n;
        }

        static float Bias(PhraseGraph phrases, int state, int id)
        {
            if (phrases == null || id == 0) return 0f;
            float delta;
            phrases.Step(state, id, out delta);
            return delta;
        }

        /// <summary>Models without durations: at most one token per frame, all hypotheses on the same frame.</summary>
        List<Token> BeamPlain(float[] enc, int te, int lang, int beam, PhraseGraph phrases)
        {
            var ep = joinEnc.Apply(enc, 0, te);
            var output = Output(lang);
            var ids = outIds[lang];
            var hyps = new List<Hypothesis> { new Hypothesis { Dec = Start(lang) } };
            var cand = new List<Candidate>();
            for (int i = 0; i < te; i++)
            {
                cand.Clear();
                var lg = output.Apply(Joint(ep, i, hyps), 0, hyps.Count);
                int vn = ids.Length;
                for (int b = 0; b < hyps.Count; b++)
                {
                    float lse = MathF32.LogSumExp(lg, b * vn, vn, MathF32.Max(lg, b * vn, vn));
                    for (int k = 0; k < vn; k++)
                    {
                        float lp = lg[b * vn + k] - lse;
                        Keep(cand, beam, new Candidate { Score = hyps[b].LogP + lp + Bias(phrases, hyps[b].Phrase, ids[k]), LogP = lp, Hyp = b, Index = k });
                    }
                }
                var next = new List<Hypothesis>();
                foreach (var c in cand) Merge(next, Extend(hyps[c.Hyp], c.Score, ids[c.Index], i, c.LogP, phrases));
                AdvancePending(next, lang);
                hyps = next;
            }
            return Best(hyps, phrases);
        }

        /// <summary>Models with a duration head: a hypothesis moves on by the duration of each token.</summary>
        List<Token> BeamWithDurations(float[] enc, int te, int lang, int beam, PhraseGraph phrases)
        {
            var ep = joinEnc.Apply(enc, 0, te);
            var output = Output(lang);
            var ids = outIds[lang];
            var at = new List<Hypothesis>[te];
            for (int i = 0; i < te; i++) at[i] = new List<Hypothesis>();
            var done = new List<Hypothesis>();
            at[0].Add(new Hypothesis { Dec = Start(lang) });
            List<Candidate> top = new List<Candidate>(), cand = new List<Candidate>();
            int vn = ids.Length, dn = duration.N;
            for (int i = 0; i < te; i++)
            {
                var cur = at[i];
                at[i] = null;
                for (int round = 0; round <= MaxZeroDuration && cur.Count > 0; round++)
                {
                    cur = cur.OrderByDescending(h => h.LogP).Take(beam).ToList();
                    AdvancePending(cur, lang);
                    var stay = new List<Hypothesis>();      // zero durations: the same frame, next round
                    var joint = Joint(ep, i, cur);
                    float[] lt = output.Apply(joint, 0, cur.Count), ld = duration.Apply(joint, 0, cur.Count);
                    for (int b = 0; b < cur.Count; b++)
                    {
                        var hy = cur[b];
                        float lse = MathF32.LogSumExp(lt, b * vn, vn, MathF32.Max(lt, b * vn, vn));
                        float lsd = MathF32.LogSumExp(ld, b * dn, dn, MathF32.Max(ld, b * dn, dn));
                        top.Clear();
                        float worst = float.NegativeInfinity;
                        for (int k = 0; k < vn; k++)
                        {
                            float lp = lt[b * vn + k] - lse;
                            if (phrases == null && lp <= worst) continue;
                            Keep(top, beam, new Candidate { Score = lp + Bias(phrases, hy.Phrase, ids[k]), LogP = lp, Index = k });
                            if (top.Count == beam) worst = top[beam - 1].Score;
                        }
                        cand.Clear();
                        foreach (var c in top)
                            for (int d = ids[c.Index] == 0 ? 1 : 0; d < dn; d++)
                                Keep(cand, beam, new Candidate { Score = hy.LogP + c.Score + (ld[b * dn + d] - lsd), LogP = c.LogP, Index = c.Index, Step = d });
                        foreach (var c in cand)
                            Merge(c.Step == 0 ? stay : i + c.Step >= te ? done : at[i + c.Step], Extend(hy, c.Score, ids[c.Index], i, c.LogP, phrases));
                    }
                    cur = stay;
                }
                // still here after so many zero durations: moved on by one frame
                foreach (var h in cur) Merge(i + 1 >= te ? done : at[i + 1], h);
            }
            return Best(done, phrases);
        }

        #endregion

        #region End of turn

        /// <summary>P(the speaker has finished) at the end of the encoded audio, or null without the head.</summary>
        public float? EndOfTurn(float[] enc, int te, int lang)
        {
            if (headE == null || te == 0) return null;
            var ids = Greedy(enc, te, lang).Select(k => k.Id).Where(i => i != Words.EndOfTurn).ToList();
            var last = new int[context];
            for (int k = 0; k < context; k++)
            {
                int j = ids.Count - context + k;
                last[k] = j < 0 ? 0 : ids[j];
            }
            var y = Stateless(new[] { last }, 1);
            if (lstmIn != null)
            {
                float[] h = new float[lstmRec.K], c = new float[lstmRec.K];
                ids.Insert(0, 0);
                foreach (int id in ids) Lstm.Step(lstmIn.Apply(embedding, id * decDim, 1), lstmRec.Apply(h, 0, 1), 0, h.Length, h, c);
                var p = lstmProj.Apply(h, 0, 1);
                for (int i = 0; i < y.Length; i++) y[i] += lstmGate * p[i];
            }

            int n = Math.Min(te, HeadFrames), hd = headE.N;
            var e = headE.Apply(enc, (te - n) * encoder.OutputDim, n);
            MathF32.Gelu(e);
            MathF32.Add(e, 0, headPos, (HeadFrames - n) * hd, n * hd);
            var att = headAtt.Apply(e, 0, n);
            fixed (float* a = att) MathF32.Softmax(a, n);
            var x = new float[2 * hd + headD.N];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < hd; j++) x[j] += att[i] * e[i * hd + j];
            Array.Copy(e, (n - 1) * hd, x, hd, hd);
            var dd = headD.Apply(y, 0, 1);
            MathF32.Gelu(dd);
            Array.Copy(dd, 0, x, 2 * hd, dd.Length);
            var o = headOut0.Apply(x, 0, 1);
            MathF32.Gelu(o);
            return MathF32.Sigmoid(headOut2.Apply(o, 0, 1)[0]);
        }

        /// <summary>Names and rare words of texts with weights; see PhraseFinder.</summary>
        public List<string> FindPhrases(int lang, IEnumerable<KeyValuePair<string, float>> texts, int most)
        {
            return PhraseFinder.Find(Pieces, outIds[lang], texts, most);
        }

        public PhraseGraph BuildPhrases(int lang, IEnumerable<string> phrases, float score) => PhraseGraph.Build(Pieces, outIds[lang], phrases, score);

        #endregion
    }
}
