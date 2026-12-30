const $ = id => document.getElementById(id);
const RATE = 16000;
const worker = new Worker('worker.js', { type: 'module' });

let ready = false, session = 0, mic = null, working = false;
let chunks = [], length = 0;            // the audio of this session, to play words
let levels = [];                        // loudness of each 0.1 s, for the picture
let words = [], preview = '', paragraph = null, player = null;

const store = {
  get(k) { try { return localStorage.getItem('tinyasr.' + k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem('tinyasr.' + k, v); } catch { /* not kept */ } },
};

// ---- options

const known = ['auto', 'en', 'ru', 'uk'];
const language = () => document.querySelector('[name=language]:checked').value;
const setLanguage = l => { document.querySelector(`[name=language][value=${l}]`).checked = true; };
setLanguage(known.includes(store.get('language')) ? store.get('language') : 'auto');
$('languages').onchange = () => store.set('language', language());
$('phrases').value = store.get('phrases') ?? '';
$('phrases').onchange = () => store.set('phrases', $('phrases').value);
$('device').onchange = () => store.set('device', $('device').value);

async function listDevices() {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  const all = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'audioinput');
  const chosen = $('device').value || store.get('device') || '';
  // without permission the browser gives no names and no ids
  const named = all.filter(d => d.deviceId && d.deviceId !== 'default' && d.deviceId !== 'communications');
  $('device').replaceChildren(new Option('Default', ''), ...named.map((d, i) => new Option(d.label || `Microphone ${i + 1}`, d.deviceId)));
  if (named.some(d => d.deviceId === chosen)) $('device').value = chosen;
  return all;
}
listDevices();
navigator.mediaDevices?.addEventListener?.('devicechange', listDevices);

function problem(text) {
  $('problem').textContent = text ?? '';
  $('problem').hidden = !text;
}

// ---- microphone

async function openMic() {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error('This browser gives pages no access to a microphone. The page must be opened over https.');
  const processing = { echoCancellation: false, noiseSuppression: false, autoGainControl: true };
  const id = $('device').value;
  const tries = id ? [{ ...processing, deviceId: { exact: id } }, processing, true] : [processing, true];
  let error;
  for (const audio of tries) {
    try { return await navigator.mediaDevices.getUserMedia({ audio }); }
    catch (e) {
      error = e;
      if (e.name === 'NotAllowedError') break;
    }
  }
  // the default device may be missing while others work
  if (error.name !== 'NotAllowedError')
    for (const d of await listDevices()) {
      if (!d.deviceId || d.deviceId === 'default') continue;
      try { return await navigator.mediaDevices.getUserMedia({ audio: { deviceId: { exact: d.deviceId } } }); } catch { /* the next one */ }
    }
  throw new Error(explain(error));
}

function explain(e) {
  switch (e.name) {
    case 'NotAllowedError':
      return /system/i.test(e.message)
        ? 'The operating system does not let the browser use the microphone.\nWindows: Settings, Privacy, Microphone, allow desktop apps. macOS: System Settings, Privacy & Security, Microphone.'
        : 'The browser blocks the microphone for this page. Click the icon at the left of the address, allow the microphone and try again.';
    case 'NotFoundError':
      return 'The browser sees no microphone. Check that one is connected and enabled in the sound settings of the system. You can still open an audio file.';
    case 'NotReadableError':
      return 'The microphone does not start. Another program may be using it alone, or its driver has failed. Close that program or choose another microphone above.';
    default:
      return `The microphone does not start: ${e.message || e.name}`;
  }
}

async function startMic() {
  problem();
  $('record').disabled = true;
  let stream, context;
  try {
    stream = await openMic();
    context = new AudioContext();
    await context.audioWorklet.addModule('recorder.js');
    await context.resume();
    const node = new AudioWorkletNode(context, 'recorder', { numberOfOutputs: 0 });
    context.createMediaStreamSource(stream).connect(node);
    begin(true);
    node.port.onmessage = ({ data }) => { if (mic?.node === node) feed(data); };
    mic = { stream, context, node };
    stream.getAudioTracks()[0].onended = () => { problem('The microphone was disconnected.'); stopMic(); };
    $('record').classList.add('on');
    $('record').setAttribute('aria-label', 'Stop recording');
    const id = stream.getAudioTracks()[0].getSettings().deviceId;
    await listDevices();
    if ([...$('device').options].some(o => o.value === id)) $('device').value = id;
    const quietIn = session;
    setTimeout(() => {
      if (mic && session === quietIn && Math.max(...levels) < 0.0005)
        problem('The microphone is on but gives only silence. It may be muted, or it is not the one you speak into: choose another one above.');
    }, 4000);
  } catch (e) {
    stream?.getTracks().forEach(t => t.stop());
    context?.close();
    problem(e.message);
  }
  $('record').disabled = false;
  controls();
}

function stopMic() {
  if (!mic) return;
  const { stream, context } = mic;
  mic = null;
  stream.getTracks().forEach(t => { t.onended = null; t.stop(); });
  context.close();
  $('record').classList.remove('on');
  $('record').setAttribute('aria-label', 'Start recording');
  finish();
}

$('record').onclick = () => mic ? stopMic() : startMic();

// ---- recognition

function begin(live) {
  stopPlaying();
  session++;
  chunks = [];
  levels = [];
  words = [];
  length = 0;
  preview = '';
  paragraph = null;
  working = true;
  $('text').replaceChildren();
  $('result').hidden = false;
  $('stats').textContent = live ? 'Listening' : 'Recognizing';
  worker.postMessage({ type: 'start', session, live, language: language(), beam: 4, phrases: $('phrases').value });
  controls();
}

function feed(samples) {
  chunks.push(samples);
  length += samples.length;
  for (let i = 0; i < samples.length; i += 1600) {
    let s = 0;
    const end = Math.min(i + 1600, samples.length);
    for (let j = i; j < end; j++) s += samples[j] * samples[j];
    levels.push(Math.sqrt(s / (end - i)));
  }
  const copy = samples.slice();
  worker.postMessage({ type: 'audio', session, samples: copy }, [copy.buffer]);
  draw();
}

function finish() {
  $('stats').textContent = 'Recognizing';
  worker.postMessage({ type: 'finish', session });
  controls();
}

function controls() {
  const idle = ready && !mic;
  $('open').disabled = !idle;
  document.querySelectorAll('[data-sample]').forEach(b => { b.disabled = !idle; });
  document.querySelectorAll('[name=language]').forEach(b => { b.disabled = !!mic; });
  $('device').disabled = !!mic;
  $('phrases').disabled = !!mic;
  $('stop').hidden = !working || !!mic;
  $('play').disabled = !!mic || !length;
  $('copy').disabled = !words.length;
}

$('stop').onclick = () => {
  session++;                // what the worker still sends is ignored
  working = false;
  $('stats').textContent = 'Stopped';
  controls();
};

// while recording: starts over; otherwise removes the text and the audio
$('clear').onclick = () => {
  if (mic) {
    begin(true);
    draw();
    return;
  }
  stopPlaying();
  session++;
  working = false;
  chunks = [];
  levels = [];
  words = [];
  length = 0;
  paragraph = null;
  $('text').replaceChildren();
  $('result').hidden = true;
  problem();
  draw();
  controls();
};

const time = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

worker.onmessage = ({ data: m }) => {
  if (m.type === 'progress') {
    const mb = b => (b / 1e6).toFixed(0);
    $('bar').style.width = `${m.total ? Math.min(100, 100 * m.got / m.total) : 50}%`;
    $('status').textContent = m.total ? `Loading the model, ${mb(m.got)} of ${mb(m.total)} MB. It is kept for the next visit.` : `Loading the model, ${mb(m.got)} MB`;
  } else if (m.type === 'preparing') {
    $('bar').style.width = '100%';
    $('status').textContent = 'Preparing';
  } else if (m.type === 'ready') {
    ready = true;
    $('loading').hidden = true;
    $('record').disabled = false;
    controls();
  } else if (m.type === 'error') {
    problem(m.message);
    working = false;
    if (mic) stopMic();
    if (m.fatal) $('loading').hidden = true;
    controls();
  } else if (m.session === session) {
    if (m.type === 'words') addWords(m.words);
    else if (m.type === 'preview') setPreview(m.text);
    else if (m.type === 'done') {
      working = false;
      setPreview('');
      $('stats').textContent = words.length
        ? `${time(m.heard)} of audio, computed in ${m.busy.toFixed(1)} s: ${(m.heard / m.busy).toFixed(1)}x faster than real time`
        : 'No speech found';
      controls();
    }
  }
};
worker.onerror = e => {
  $('loading').hidden = true;
  problem(`The recognizer does not start: ${e.message || 'this browser may be too old'}`);
};

function addWords(list) {
  const last = words[words.length - 1];
  // a long pause after a sentence starts a paragraph
  if (!paragraph || (list.length && last && list[0].start - last.end > 1.5 && /[.!?…]["»”]?$/.test(last.text))) {
    paragraph = document.createElement('p');
    $('text').append(paragraph);
  }
  setPreview('');
  for (const w of list) {
    const s = document.createElement('span');
    s.className = 'word';
    s.textContent = w.text;
    s.title = `${w.start.toFixed(2)} s`;
    w.element = s;
    s.onclick = () => play(w.start, w.end);
    paragraph.append(s, ' ');
    words.push(w);
  }
  if (!mic && working) $('stats').textContent = `Recognizing, ${time(list.at(-1)?.end ?? 0)} of ${time(length / RATE)}`;
  controls();
}

function setPreview(text) {
  $('text').querySelector('.preview')?.remove();
  if (!text) return;
  if (!paragraph) {
    paragraph = document.createElement('p');
    $('text').append(paragraph);
  }
  const s = document.createElement('span');
  s.className = 'preview';
  s.textContent = text;
  paragraph.append(s);
}

$('copy').onclick = async () => {
  const text = [...$('text').children].map(p => p.textContent.trim()).join('\n\n');
  try {
    await navigator.clipboard.writeText(text);
    $('copy').textContent = 'Copied';
  } catch {
    getSelection().selectAllChildren($('text'));
    $('copy').textContent = 'Selected';
  }
  setTimeout(() => { $('copy').textContent = 'Copy text'; }, 1500);
};

// ---- files

async function recognizeFile(blob) {
  if (!ready || mic) return;
  problem();
  let audio;
  try {
    // decodes and converts to 16 kHz
    audio = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await blob.arrayBuffer());
  } catch {
    problem('The browser cannot read this file as audio.');
    return;
  }
  const mono = new Float32Array(audio.length);
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const x = audio.getChannelData(c);
    for (let i = 0; i < x.length; i++) mono[i] += x[i] / audio.numberOfChannels;
  }
  begin(false);
  feed(mono);
  finish();
}

$('open').onclick = () => $('file').click();
$('file').onchange = () => {
  if ($('file').files[0]) recognizeFile($('file').files[0]);
  $('file').value = '';
};
document.querySelectorAll('[data-sample]').forEach(b => {
  b.onclick = async () => {
    if (language() !== 'auto') setLanguage(b.dataset.sample);
    try {
      const r = await fetch(`samples/${b.dataset.sample}.wav`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      await recognizeFile(await r.blob());
    } catch (e) { problem(`Could not load the sample: ${e.message}`); }
  };
});
let drags = 0;
addEventListener('dragenter', () => { drags++; $('drop').hidden = !ready || !!mic; });
addEventListener('dragleave', () => { if (--drags <= 0) { drags = 0; $('drop').hidden = true; } });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => {
  e.preventDefault();
  drags = 0;
  $('drop').hidden = true;
  if (e.dataTransfer.files[0]) recognizeFile(e.dataTransfer.files[0]);
});

// ---- playing

function stopPlaying() {
  if (!player) return;
  const p = player;
  player = null;
  p.source.onended = null;
  p.source.stop();
  p.context.close();
  document.querySelector('.word.now')?.classList.remove('now');
  $('play').textContent = 'Play';
}

function play(from, to) {
  stopPlaying();
  if (mic || !length) return;
  const context = new AudioContext(), buffer = context.createBuffer(1, length, RATE), data = buffer.getChannelData(0);
  let at = 0;
  for (const c of chunks) { data.set(c, at); at += c.length; }
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  const start = Math.max(0, from - 0.05);
  source.start(0, start, to === undefined ? undefined : to - start + 0.1);
  player = { context, source };
  $('play').textContent = 'Stop playing';
  source.onended = stopPlaying;
  const mine = player, zero = context.currentTime;
  const follow = () => {
    if (player !== mine) return;
    const t = start + context.currentTime - zero, w = words.find(w => t >= w.start && t < w.end);
    const now = document.querySelector('.word.now');
    if (now !== w?.element) {
      now?.classList.remove('now');
      w?.element.classList.add('now');
    }
    requestAnimationFrame(follow);
  };
  follow();
}
$('play').onclick = () => player ? stopPlaying() : play(0);

// ---- picture

function draw() {
  const c = $('wave'), k = devicePixelRatio || 1, w = c.clientWidth * k, h = c.clientHeight * k;
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const g = c.getContext('2d'), step = 6 * k, n = Math.floor(w / step);
  g.clearRect(0, 0, w, h);
  const probe = getComputedStyle($(mic ? 'record' : 'clock'));
  g.fillStyle = mic ? probe.backgroundColor : probe.color;
  // while recording the last seconds, afterwards the whole recording
  const shown = mic || !levels.length ? levels.slice(-n) : Array.from({ length: Math.min(n, levels.length) }, (_, i, m = Math.min(n, levels.length)) =>
    Math.max(...levels.slice(Math.floor(i * levels.length / m), Math.max(Math.floor(i * levels.length / m) + 1, Math.floor((i + 1) * levels.length / m)))));
  for (let i = 0; i < n; i++) {
    const v = shown[i - (mic ? n - shown.length : 0)] ?? 0;
    const y = Math.max(3 * k, Math.min(1, Math.sqrt(v) * 1.8) * h);
    g.globalAlpha = v ? 1 : 0.3;
    g.beginPath();
    g.roundRect(i * step, (h - y) / 2, 3 * k, y, 1.5 * k);
    g.fill();
  }
  $('clock').textContent = time(length / RATE);
}
addEventListener('resize', draw);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
draw();
controls();
