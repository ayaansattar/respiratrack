import { expect, it } from 'vitest'
import { validateWav } from '../src/audio'
import { Resampler } from '../public/resample.js'

function pcm() {
  const wav = new ArrayBuffer(48)
  const view = new DataView(wav)
  for (const [start, tag] of [[0, 'RIFF'], [8, 'WAVE'], [12, 'fmt '], [36, 'data']] as const) {
    for (let i = 0; i < tag.length; i++) view.setUint8(start + i, tag.charCodeAt(i))
  }
  view.setUint32(4, 40, true)
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, 16_000, true)
  view.setUint32(28, 32_000, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  view.setUint32(40, 4, true)
  return wav
}

it('accepts PCM WAV and rejects malformed, non-PCM and truncated WAV data', () => {
  const good = pcm()
  expect(() => validateWav(good)).not.toThrow()
  expect(() => validateWav(good.slice(0, -1))).toThrow(/valid PCM WAV/)
  new DataView(good).setUint16(20, 3, true)
  expect(() => validateWav(good)).toThrow(/valid PCM WAV/)
  expect(() => validateWav(new ArrayBuffer(16))).toThrow(/valid PCM WAV/)
})

it.each([44_100, 48_000, 96_000])('resamples %i Hz across block boundaries without drift and rejects aliasing', rate => {
  const audible: number[] = []
  const ultrasonic: number[] = []
  const good = new Resampler(rate, (value: number) => audible.push(value))
  const bad = new Resampler(rate, (value: number) => ultrasonic.push(value))
  const frames = rate + 157
  for (let offset = 0; offset < frames; offset += 127) {
    for (let i = offset; i < Math.min(offset + 127, frames); i++) {
      good.push(Math.sin(2 * Math.PI * 1000 * i / rate))
      bad.push(Math.sin(2 * Math.PI * 11000 * i / rate))
    }
  }
  good.finish()
  bad.finish()
  expect(audible).toHaveLength(Math.round(frames * 16_000 / rate))
  const interior = audible.slice(128, -128)
  let signalError = 0
  let aliasEnergy = 0
  for (let i = 0; i < interior.length; i++) {
    const sample = i + 128
    signalError += (interior[i] - Math.sin(2 * Math.PI * 1000 * sample / 16000)) ** 2
    aliasEnergy += ultrasonic[sample] ** 2
  }
  expect(Math.sqrt(signalError / interior.length)).toBeLessThan(0.004)
  expect(Math.sqrt(aliasEnergy / interior.length)).toBeLessThan(0.004)
})

it('passes through 16 kHz data without changing sample values', () => {
  const output: number[] = []
  const resampler = new Resampler(16_000, (value: number) => output.push(value))
  const input = [0.1, 0.2, -0.5, 0]
  input.forEach(value => resampler.push(value))
  resampler.finish()
  expect(output).toEqual(input)
})
