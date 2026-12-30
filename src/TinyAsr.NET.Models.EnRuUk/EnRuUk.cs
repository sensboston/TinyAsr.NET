using System.IO;

namespace TinyAsr.Models
{
    /// <summary>The files of the English, Russian and Ukrainian model, to pass to a Recognizer.</summary>
    public static class EnRuUk
    {
        /// <summary>The recognizer model (gzipped .tzf).</summary>
        public static byte[] Model() => Read("en-ru-uk.tzf.gz");

        /// <summary>The voice activity detector (gzipped silero_vad.onnx).</summary>
        public static byte[] Vad() => Read("silero_vad.onnx.gz");

        static byte[] Read(string name)
        {
            using (var s = typeof(EnRuUk).Assembly.GetManifestResourceStream(name))
            {
                var b = new byte[s.Length];
                for (int at = 0, n; at < b.Length; at += n)
                    if ((n = s.Read(b, at, b.Length - at)) == 0) throw new EndOfStreamException(name);
                return b;
            }
        }
    }
}
