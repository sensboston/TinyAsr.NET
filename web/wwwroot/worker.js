// Runs the recognizer away from the page, so that the page stays responsive.
import { dotnet } from './_framework/dotnet.js';

const CACHE = 'tinyasr-models-1';
let asr, session = 0, live = false, finished = false, pumping = false;
let busy = 0, heard = 0, fresh = false, previewCost = 0, previewAt = 0;

async function download(file, onProgress) {
  const url = new URL('models/' + file, import.meta.url).href;
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* private window: no cache */ }
  const hit = cache && await cache.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Could not download ${file}: HTTP ${r.status}`);
  const total = +r.headers.get('content-length') || 0, parts = [];
  let got = 0;
  for (const reader = r.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(got, total);
  }
  const all = new Uint8Array(got);
  let at = 0;
  for (const p of parts) { all.set(p, at); at += p.length; }
  try { await cache?.put(url, new Response(all)); } catch { /* no room: download again next time */ }
  return all;
}

async function load() {
  const [runtime, model, vad] = await Promise.all([
    dotnet.create(),
    download('en-ru-uk.tzf.gz', (got, total) => postMessage({ type: 'progress', got, total })),
    download('silero_vad.onnx.gz', () => { }),
  ]);
  postMessage({ type: 'preparing' });
  const exports = await runtime.getAssemblyExports(runtime.getConfig().mainAssemblyName);
  asr = exports.TinyAsr.Web.Program;
  asr.Load(model, vad);
  postMessage({ type: 'ready' });
}

// lets the messages that have arrived meanwhile go first
const breath = () => new Promise(r => setTimeout(r));

async function pump() {
  if (pumping) return;
  pumping = true;
  try {
    for (; ;) {
      await breath();
      const mine = session;
      let t = performance.now();
      const words = asr.Read();
      busy += performance.now() - t;
      if (words !== null) {
        postMessage({ type: 'words', session: mine, words: words.split('\n').filter(Boolean).map(l => {
          const [start, end, text] = l.split('\t');
          return { start: +start, end: +end, text };
        }) });
        continue;
      }
      if (finished) {
        postMessage({ type: 'done', session: mine, busy: busy / 1000, heard });
        finished = false;
        break;
      }
      // a preview at most half of the time, and only when there is something new
      t = performance.now();
      if (!live || !fresh || t - previewAt < Math.max(400, previewCost)) break;
      fresh = false;
      const text = asr.Preview();
      previewAt = performance.now();
      previewCost = previewAt - t;
      postMessage({ type: 'preview', session: mine, text });
    }
  } catch (e) {
    postMessage({ type: 'error', message: String(e?.message ?? e) });
  } finally {
    pumping = false;
  }
}

onmessage = ({ data: m }) => {
  try {
    if (m.type === 'start') {
      asr.Start(m.language, m.beam, m.phrases);
      session = m.session;
      live = m.live;
      finished = fresh = false;
      busy = heard = previewCost = previewAt = 0;
    } else if (m.session !== session) {
      return;
    } else if (m.type === 'audio') {
      asr.Push(new Uint8Array(m.samples.buffer), live);
      heard += m.samples.length / 16000;
      fresh = true;
      pump();
    } else if (m.type === 'finish') {
      asr.Finish();
      finished = true;
      live = false;
      pump();
    }
  } catch (e) {
    postMessage({ type: 'error', message: String(e?.message ?? e) });
  }
};

load().catch(e => postMessage({ type: 'error', fatal: true, message: String(e?.message ?? e) }));
