import { CHUNK_SAMPLES, Resampler } from './resample.js'

const NATIVE_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1
const MAX_PENDING = 8

class RespiraCapture extends AudioWorkletProcessor {
  constructor({ processorOptions }) {
    super()
    this.live = processorOptions.live
    this.pending = 0
    this.used = 0
    this.done = false
    this.chunk = new Float32Array(CHUNK_SAMPLES)
    this.resampler = new Resampler(sampleRate, value => {
      if (this.done) return
      this.chunk[this.used++] = Math.max(-1, Math.min(1, value))
      if (this.used === CHUNK_SAMPLES) this.sendChunk()
    })
    this.port.onmessage = ({ data }) => {
      if (data.type === 'accept') this.pending--
      if (data.type === 'schedule') this.replay = data
    }
  }

  sendChunk() {
    if (this.pending >= MAX_PENDING) {
      this.done = true
      this.port.postMessage({ type: 'overload' })
      return
    }
    const buffer = this.used === CHUNK_SAMPLES ? this.chunk.buffer : this.chunk.slice(0, this.used).buffer
    if (!NATIVE_LITTLE_ENDIAN) {
      const values = new Float32Array(buffer)
      const bytes = new DataView(buffer)
      for (let i = 0; i < values.length; i++) bytes.setFloat32(i * 4, values[i], true)
    }
    this.pending++
    this.port.postMessage({ type: 'audio', buffer }, [buffer])
    this.used = 0
    this.chunk = new Float32Array(CHUNK_SAMPLES)
  }

  process(inputs, outputs) {
    if (this.done) return false
    const channels = inputs[0]
    if (this.live && !channels.length) return true
    if (!this.live && !this.replay) return true
    const output = outputs[0]
    const blockSize = output[0].length
    const first = this.live ? 0 : Math.max(0, this.replay.start - currentFrame)
    const last = this.live ? blockSize : Math.min(blockSize, this.replay.end - currentFrame)

    for (let i = first; i < last; i++) {
      let mono = 0
      for (const channel of channels) mono += channel[i]
      this.resampler.push(channels.length ? mono / channels.length : 0)
      if (!this.live) {
        for (let c = 0; c < output.length; c++) {
          output[c][i] = (channels[c] ?? channels[0])?.[i] ?? 0
        }
      }
    }

    if (!this.live && !this.done && currentFrame + blockSize >= this.replay.end) {
      this.resampler.finish()
      if (this.used && !this.done) this.sendChunk()
      if (!this.done) this.port.postMessage({ type: 'ended' })
      this.done = true
    }
    return !this.done
  }
}

registerProcessor('respira-capture', RespiraCapture)
