// Microphone samples at the rate of the device -> 16 kHz mono, 0.1 s at a time.
class Recorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000;
    this.half = Math.ceil(16 * Math.max(1, this.step));     // half width of the windowed sinc
    this.cut = Math.min(1, 1 / this.step) * 0.95;
    this.input = new Float32Array(this.half);               // silence before the first sample
    this.at = this.half;
    this.out = new Float32Array(1600);
    this.n = 0;
  }

  process([input]) {
    if (!input.length) return true;
    const frames = input[0].length, x = new Float32Array(this.input.length + frames);
    x.set(this.input);
    for (const channel of input)
      for (let i = 0; i < frames; i++) x[this.input.length + i] += channel[i] / input.length;
    for (; this.at + this.half < x.length; this.at += this.step) {
      const from = Math.ceil(this.at - this.half), to = Math.floor(this.at + this.half);
      let s = 0;
      for (let i = Math.max(0, from); i <= to; i++) {
        const d = i - this.at, a = Math.PI * d * this.cut;
        s += x[i] * (d === 0 ? this.cut : Math.sin(a) / (Math.PI * d)) * (0.5 + 0.5 * Math.cos(Math.PI * d / this.half));
      }
      this.out[this.n++] = s;
      if (this.n === this.out.length) {
        this.port.postMessage(this.out);
        this.out = new Float32Array(1600);
        this.n = 0;
      }
    }
    const drop = Math.max(0, Math.floor(this.at - this.half));
    this.input = x.slice(drop);
    this.at -= drop;
    return true;
  }
}

registerProcessor('recorder', Recorder);
