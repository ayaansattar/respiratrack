import type { Mode, Recording } from './session'

const MAX_BYTES = 32 * 1024 * 1024
const MAX_DURATION = 300

type WorkletMessage = { type: 'audio'; buffer: ArrayBuffer } | { type: 'ended' | 'overload' }

export function validateWav(data: ArrayBuffer) {
  const view = new DataView(data)
  const tag = (i: number) => String.fromCharCode(...new Uint8Array(data, i, 4))
  const invalid = () => new Error('Choose a valid PCM WAV file (16-bit or 24-bit, mono or stereo).')
  if (data.byteLength < 44 || data.byteLength > MAX_BYTES || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw invalid()
  const limit = view.getUint32(4, true) + 8
  if (limit > data.byteLength) throw invalid()

  let format: { frame: number; rate: number } | undefined
  let audioBytes = 0
  for (let i = 12; i + 8 <= limit;) {
    const size = view.getUint32(i + 4, true)
    const start = i + 8
    if (start + size > limit) throw invalid()
    const kind = tag(i)
    if (kind === 'fmt ' && size >= 16 && !format) {
      const channels = view.getUint16(start + 2, true)
      const rate = view.getUint32(start + 4, true)
      const frame = view.getUint16(start + 12, true)
      const bits = view.getUint16(start + 14, true)
      if (view.getUint16(start, true) !== 1 || channels < 1 || channels > 2
        || (bits !== 16 && bits !== 24) || frame !== channels * bits / 8
        || rate < 8_000 || rate > 96_000 || view.getUint32(start + 8, true) !== rate * frame) throw invalid()
      format = { frame, rate }
    } else if (kind === 'data' && !audioBytes) {
      audioBytes = size
    }
    i = start + size + (size % 2)
  }
  if (!format || !audioBytes || audioBytes % format.frame) throw invalid()
  if (audioBytes / format.frame / format.rate > MAX_DURATION) throw new Error('Choose a WAV file up to five minutes long.')
}

async function readRecording(recording: Recording, signal: AbortSignal) {
  if (typeof recording !== 'string') {
    if (recording.size > MAX_BYTES) throw new Error('Choose a WAV file under 32 MiB.')
    return recording.arrayBuffer()
  }
  const response = await fetch(`/api/samples/${recording}`, { signal })
  if (!response.ok) throw new Error('The sample could not be loaded. Try again or choose a WAV file.')
  return response.arrayBuffer()
}

export function audioError(error: unknown, mode: Mode) {
  if (error instanceof DOMException) {
    if (error.name === 'NotAllowedError' || error.name === 'SecurityError') {
      return mode === 'live'
        ? 'Microphone access was denied. Allow access in this site’s browser settings, then start again.'
        : 'The browser blocked audio playback. Click Play recording to retry.'
    }
    if (error.name === 'NotFoundError') return 'No microphone was found. Connect an input device, then start again.'
    if (error.name === 'NotReadableError') return 'The audio device is unavailable. Check system audio settings and close apps using it.'
    if (error.name === 'EncodingError') return 'This WAV file could not be decoded. Try a 16-bit PCM WAV.'
  }
  return error instanceof Error ? error.message : 'Audio could not start. Check the device or recording and retry.'
}

export class AudioInput {
  private readonly context: AudioContext
  private track?: MediaStreamTrack
  private source?: AudioNode
  private node?: AudioWorkletNode
  private recording?: AudioBuffer
  private startAt = 0
  private disposed = false
  private running = false
  private stream?: MediaStream
  duration = 0
  settings?: { deviceRate?: number; contextRate: number; channelCount?: number; processing: boolean }

  constructor(private readonly mode: Mode) {
    if (!window.isSecureContext) {
      throw new Error('Open the HTTPS dashboard to use browser audio.')
    }
    if (!window.AudioContext || !window.AudioWorkletNode) {
      throw new Error('This browser does not support audio capture. Use a current version of Chrome, Edge, or Safari.')
    }
    this.context = mode === 'live' ? new AudioContext() : new AudioContext({ sampleRate: 16_000 })
  }

  async prepare(recording: Recording | null, signal: AbortSignal, onDeviceError: (message: string) => void) {
    // Resume while the click still grants playback permission.
    const resume = this.context.resume()
    const prepareSource = async () => {
      if (this.mode === 'live') {
        if (!navigator.mediaDevices?.getUserMedia) throw new Error('Microphone access is unavailable in this browser.')
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: { channelCount: { ideal: 1 }, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
        })
        if (signal.aborted || this.disposed) {
          stream.getTracks().forEach(track => track.stop())
          signal.throwIfAborted()
          throw new DOMException('Audio was closed.', 'AbortError')
        }
        this.stream = stream
        this.track = stream.getAudioTracks()[0]
        if (!this.track || this.track.readyState !== 'live') throw new Error('The microphone is no longer available.')
        this.track.onended = () => onDeviceError('The microphone disconnected. Select an available input and start again.')
        const settings = this.track.getSettings()
        this.settings = {
          deviceRate: settings.sampleRate,
          channelCount: settings.channelCount,
          contextRate: this.context.sampleRate,
          processing: [settings.echoCancellation, settings.noiseSuppression, settings.autoGainControl].some(value => value === true),
        }
        this.source = this.context.createMediaStreamSource(stream)
      } else {
        if (!recording) throw new Error('Choose a WAV file before playing a recording.')
        const bytes = await readRecording(recording, signal)
        signal.throwIfAborted()
        validateWav(bytes)
        this.recording = await this.context.decodeAudioData(bytes)
        signal.throwIfAborted()
        this.duration = this.recording.duration
      }
    }
    await Promise.all([resume, this.context.audioWorklet.addModule('/capture-worklet.js'), prepareSource()])
    signal.throwIfAborted()
    this.context.onstatechange = () => {
      if (this.running && this.context.state !== 'running') onDeviceError('Browser audio was interrupted. Start a new session to resume.')
    }
  }

  start(onMessage: (message: WorkletMessage) => void, onDeviceError: (message: string) => void) {
    const live = this.mode === 'live'
    if (this.context.state !== 'running') throw new Error('Browser audio did not start. Check your audio device and try again.')
    const node = new AudioWorkletNode(this.context, 'respira-capture', {
      outputChannelCount: [live ? 1 : 2],
      processorOptions: { live },
    })
    this.node = node
    node.port.onmessage = ({ data }: MessageEvent<WorkletMessage>) => {
      if (data.type === 'audio') node.port.postMessage({ type: 'accept' })
      onMessage(data)
    }
    node.onprocessorerror = () => onDeviceError('Audio capture stopped unexpectedly. Start a new session.')
    node.connect(this.context.destination)
    this.startAt = this.context.currentTime
    if (live) {
      this.source?.connect(node)
    } else if (this.recording) {
      const source = this.context.createBufferSource()
      source.buffer = this.recording
      source.connect(node)
      this.source = source
      const start = Math.ceil((this.context.currentTime + 0.1) * this.context.sampleRate)
      this.startAt = start / this.context.sampleRate
      node.port.postMessage({ type: 'schedule', start, end: start + this.recording.length })
      source.start(this.startAt)
    }
    this.running = true
  }

  elapsed() {
    const elapsed = Math.max(0, this.context.currentTime - this.startAt)
    return this.mode === 'replay' ? Math.min(elapsed, this.duration) : elapsed
  }

  async pause() {
    this.running = false
    await this.context.suspend()
    return this.elapsed()
  }

  async resume() {
    await this.context.resume()
    this.running = !this.disposed
  }

  close() {
    if (this.disposed) return
    this.disposed = true
    this.running = false
    if (this.track) this.track.onended = null
    this.stream?.getTracks().forEach(track => track.stop())
    if (this.source instanceof AudioBufferSourceNode) this.source.stop()
    this.source?.disconnect()
    this.recording = undefined
    if (this.node) {
      this.node.port.onmessage = null
      this.node.port.close()
      this.node.onprocessorerror = null
      this.node.disconnect()
    }
    this.context.onstatechange = null
    void this.context.close().catch(() => {})
  }
}
