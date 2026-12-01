// Tar mikrofonlyd i enhetens egen samplingsrate og leverer 16 kHz mono PCM16
// i biter på 40 ms. Små biter = lite ventetid før lyden er på vei til serveren.
class PcmDownsampler extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.pos = 0;
    this.acc = 0;
    this.count = 0;
    this.out = new Int16Array(640);
    this.n = 0;
    this.sumsq = 0;
  }

  process(inputs, outputs) {
    // Utgangen er stille (fylles med nuller); den finnes bare for at Safari skal kjøre noden.
    const out = outputs[0] && outputs[0][0];
    if (out) out.fill(0);
    const input = inputs[0];
    const ch = input && input[0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      // Gjennomsnitt over hvert vindu fungerer som et enkelt lavpassfilter.
      this.acc += ch[i];
      this.count++;
      this.pos += 1;
      if (this.pos >= this.ratio) {
        this.pos -= this.ratio;
        let v = this.acc / this.count;
        this.acc = 0;
        this.count = 0;
        if (v > 1) v = 1;
        else if (v < -1) v = -1;
        this.out[this.n++] = v < 0 ? v * 0x8000 : v * 0x7fff;
        this.sumsq += v * v;
        if (this.n === this.out.length) {
          const pcm = this.out.buffer.slice(0);
          this.port.postMessage({ pcm, level: Math.sqrt(this.sumsq / this.n) }, [pcm]);
          this.n = 0;
          this.sumsq = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("pcm-downsampler", PcmDownsampler);
