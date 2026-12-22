// Downsample the browser's actual device rate to a continuous 16 kHz mono stream.
class LocalMicrophone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.remaining = this.ratio;
    this.sum = 0;
    this.block = new Int16Array(320); // 20 ms capture clock at 16 kHz
    this.count = 0;
    this.sent = 0;
    this.peak = 0;
    this.running = true;
    this.port.onmessage = e => {
      if (e.data === "stop" && this.running) {
        this.running = false;
        this.flush();
        this.port.postMessage({end:true, samples:this.sent});
      }
    };
  }
  flush() {
    if (!this.count) return;
    const pcm = this.block.slice(0,this.count);
    this.port.postMessage({pcm:pcm.buffer, peak:this.peak, offset:this.sent},[pcm.buffer]);
    this.sent += this.count;
    this.count = 0;
    this.peak = 0;
  }
  process(inputs) {
    if (!this.running) return false;
    const input = inputs[0]?.[0];
    if (!input) return true;
    for (const sample of input) {
      let width = 1;
      while (width > 1e-8) {
        const take = Math.min(width, this.remaining);
        this.sum += take * sample;
        this.remaining -= take;
        width -= take;
        if (this.remaining < 1e-8) {
          const value = Math.max(-1,Math.min(1,this.sum / this.ratio));
          this.block[this.count++] = Math.round(value * (value < 0 ? 32768 : 32767));
          this.peak = Math.max(this.peak,Math.abs(value));
          this.sum = 0;
          this.remaining = this.ratio;
          if (this.count === this.block.length) this.flush();
        }
      }
    }
    return true;
  }
}
registerProcessor("local-microphone",LocalMicrophone);
