// Mic capture: resample to 16 kHz (linear) and emit fixed 20 ms int16 frames (320 samples).
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000; // input samples per output sample
    this.pos = 0;                    // fractional read position into current input
    this.prev = 0;                   // last sample of previous block (for interpolation)
    this.out = new Int16Array(320);
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    const len = ch.length;
    // virtual signal: index -1 is this.prev, 0..len-1 is ch
    while (this.pos < len - 1 + 1e-9 && Math.floor(this.pos) + 1 <= len - 1) {
      const i = Math.floor(this.pos), f = this.pos - i;
      const a = i < 0 ? this.prev : ch[i], b = ch[i + 1];
      const v = Math.max(-1, Math.min(1, a + (b - a) * f));
      this.out[this.n++] = v < 0 ? v * 32768 : v * 32767;
      if (this.n === 320) {
        const buf = this.out.buffer;
        this.port.postMessage(buf, [buf]);
        this.out = new Int16Array(320);
        this.n = 0;
      }
      this.pos += this.ratio;
    }
    this.pos -= len;
    this.prev = ch[len - 1];
    return true;
  }
}
registerProcessor("mic-processor", MicProcessor);
