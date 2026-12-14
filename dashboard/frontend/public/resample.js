export const TARGET_RATE = 16_000
export const CHUNK_SAMPLES = 1_600

const TAPS = 127
const HALF = (TAPS - 1) / 2
const PHASES = 128
const BUFFER = 256

// Blackman-windowed sinc. Fractional-delay phases provide a low-pass filter
// before decimation, with a transition band below the output Nyquist frequency.
function filterBank(inputRate) {
  const cutoff = 0.44 * Math.min(1, TARGET_RATE / inputRate)
  return Array.from({ length: PHASES }, (_, phase) => {
    const taps = new Float64Array(TAPS)
    let sum = 0
    for (let i = 0; i < TAPS; i++) {
      const t = i - HALF - phase / PHASES
      const sinc = t === 0 ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * t) / (Math.PI * t)
      const window = 0.42 - 0.5 * Math.cos(2 * Math.PI * i / (TAPS - 1))
        + 0.08 * Math.cos(4 * Math.PI * i / (TAPS - 1))
      taps[i] = window * sinc
      sum += taps[i]
    }
    return taps.map(value => value / sum)
  })
}

export class Resampler {
  constructor(inputRate, emit) {
    this.inputRate = inputRate
    this.emit = emit
    this.buffer = new Float32Array(BUFFER)
    this.inputCount = 0
    this.outputCount = 0
    this.filters = inputRate === TARGET_RATE ? null : filterBank(inputRate)
  }

  push(value) {
    if (!this.filters) {
      this.inputCount++
      this.outputCount++
      this.emit(value)
      return
    }
    this.buffer[this.inputCount % BUFFER] = value
    this.inputCount++
    this.drain(this.inputCount - 1 - HALF, Infinity)
  }

  drain(lastCenter, maxOutputs) {
    while (this.outputCount < maxOutputs) {
      // Integer arithmetic against the original origin avoids block-boundary
      // drift at fractional rates such as 44.1 kHz.
      const position = this.outputCount * this.inputRate
      const center = Math.floor(position / TARGET_RATE)
      if (center > lastCenter) return
      const phase = Math.floor((position % TARGET_RATE) * PHASES / TARGET_RATE)
      const taps = this.filters[phase]
      let value = 0
      for (let tap = 0; tap < TAPS; tap++) {
        const index = center + tap - HALF
        if (index >= 0 && index < this.inputCount) value += this.buffer[index % BUFFER] * taps[tap]
      }
      this.outputCount++
      this.emit(value)
    }
  }

  finish() {
    if (this.filters) {
      this.drain(this.inputCount, Math.round(this.inputCount * TARGET_RATE / this.inputRate))
    }
  }
}
