import { useEffect, useRef, useState } from 'react'
import { AudioInput, audioError } from './audio'
import { applyResult, inferenceSocketUrl, newSession, type Mode, type Phase, type Recording, type Response } from './session'

const BACKLOG = 8
export const SESSION_PHASES = ['starting', 'active', 'pausing', 'paused', 'resuming', 'finishing', 'stopping'] as const
type SessionPhase = typeof SESSION_PHASES[number]
export const hasSession = (phase: Phase): phase is SessionPhase => SESSION_PHASES.some(value => value === phase)

type Run = {
  abort: AbortController
  input?: AudioInput
  socket?: WebSocket
  wait?: number
  watchdog?: number
  id?: string
  sent: number
  received: number
  phase: SessionPhase
}

function dispose(run: Run | null) {
  if (!run) return
  run.abort.abort()
  run.input?.close()
  window.clearTimeout(run.wait)
  window.clearTimeout(run.watchdog)
  if (run.socket) {
    run.socket.onopen = null
    run.socket.onmessage = null
    run.socket.onclose = null
    run.socket.onerror = null
    run.socket.close()
  }
}

export function useMonitor() {
  const current = useRef<Run | null>(null)
  const [phase, setPhase] = useState<Phase>('idle')
  const [session, setSession] = useState(newSession)
  const [error, setError] = useState('')
  const [duration, setDuration] = useState(0)
  const [pausedAt, setPausedAt] = useState(0)
  const [episodeGap, setEpisodeGap] = useState<number>()
  const [settings, setSettings] = useState<AudioInput['settings']>()

  useEffect(() => {
    const cleanup = () => {
      const run = current.current
      current.current = null
      dispose(run)
    }
    const restore = (event: PageTransitionEvent) => {
      if (event.persisted) setPhase(previous => hasSession(previous) ? 'stopped' : previous)
    }
    window.addEventListener('pagehide', cleanup)
    window.addEventListener('pageshow', restore)
    return () => {
      cleanup()
      window.removeEventListener('pagehide', cleanup)
      window.removeEventListener('pageshow', restore)
    }
  }, [])

  function end(run: Run, next: Phase, message = '') {
    if (current.current !== run) return
    current.current = null
    dispose(run)
    setError(message)
    setPhase(next)
  }

  function reset() {
    const run = current.current
    current.current = null
    dispose(run)
    setSession(newSession())
    setError('')
    setDuration(0)
    setPausedAt(0)
    setSettings(undefined)
    setPhase('idle')
  }

  function waitForReply(run: Run, message: string, timeout = 10_000) {
    window.clearTimeout(run.wait)
    run.wait = window.setTimeout(() => end(run, 'error', message), timeout)
  }

  function watchAudio(run: Run) {
    window.clearTimeout(run.watchdog)
    if (run.phase === 'active') {
      run.watchdog = window.setTimeout(() => end(run, 'error', 'Audio input stopped. Check the device and start again.'), 3_000)
    }
  }

  async function start(mode: Mode, recording: Recording | null) {
    if (current.current) return
    const run: Run = { abort: new AbortController(), phase: 'starting', sent: 0, received: 0 }
    current.current = run
    setSession(newSession())
    setError('')
    setDuration(0)
    setPausedAt(0)
    setSettings(undefined)
    setPhase('starting')
    const fail = (message: string) => end(run, 'error', message)
    const overload = () => fail('The connection or inference server is too slow to keep up. Start a new session to retry.')
    try {
      const input = new AudioInput(mode)
      run.input = input
      await input.prepare(recording, run.abort.signal, fail)
      if (current.current !== run) return
      setDuration(input.duration)
      setSettings(input.settings)

      const socket = new WebSocket(inferenceSocketUrl(window.location.href))
      run.socket = socket
      const unavailable = 'The inference server may be waking up. Wait a moment and try again.'
      waitForReply(run, unavailable, 75_000)
      socket.onclose = () => fail(run.id
        ? 'Connection to the inference server was lost. Start a new session to reconnect.'
        : unavailable)
      socket.onmessage = ({ data }) => {
        if (current.current !== run) return
        let response: Response
        try {
          response = JSON.parse(data)
        } catch {
          fail('The server sent an unreadable response. Restart the dashboard server.')
          return
        }
        if (response.type === 'error') {
          fail(response.message)
        } else if (response.type === 'ready' && run.phase === 'starting' && !run.id) {
          if (response.protocol !== 1 || response.encoding !== 'f32le'
            || response.sample_rate !== 16_000 || response.chunk_samples !== 1_600) {
            fail('Audio protocol mismatch. Rebuild the frontend and restart the dashboard server.')
            return
          }
          setEpisodeGap(response.episode_gap_s)
          waitForReply(run, 'The inference session could not start. Try again shortly.')
          socket.send(JSON.stringify({ type: 'start', mode }))
        } else if (response.type === 'started' && run.phase === 'starting') {
          window.clearTimeout(run.wait)
          run.id = response.session_id
          setSession({ ...newSession(), id: run.id })
          run.phase = 'active'
          try {
            input.start(message => {
              // A frame posted before the AudioContext suspended can arrive
              // while pausing or paused. Keep it in the same inference stream.
              if (current.current !== run || run.phase === 'stopping' || run.phase === 'finishing') return
              window.clearTimeout(run.watchdog)
              if (message.type === 'overload') {
                overload()
              } else if (message.type === 'audio') {
                if (run.sent - run.received >= BACKLOG || socket.bufferedAmount >= BACKLOG * 6_400) {
                  overload()
                  return
                }
                if (socket.readyState !== WebSocket.OPEN) {
                  fail('Connection to the dashboard server was lost. Start a new session.')
                  return
                }
                run.sent++
                socket.send(message.buffer)
                watchAudio(run)
              } else {
                run.phase = 'finishing'
                setPhase('finishing')
                if (socket.readyState === WebSocket.OPEN) {
                  socket.send(JSON.stringify({ type: 'finish' }))
                  waitForReply(run, 'The server did not finish replay. Check the server log and try again.')
                } else {
                  fail('Connection to the dashboard server was lost. Start a new session.')
                }
              }
            }, fail)
            watchAudio(run)
          } catch (cause) {
            fail(audioError(cause, mode))
          }
        } else if ('session_id' in response && response.session_id === run.id) {
          if (response.type === 'update') {
            run.received = Math.max(run.received, response.sequence)
            if (run.phase === 'active' && response.sequence === 1) setPhase('active')
            setSession(previous => applyResult(previous, response))
          } else if (response.type === 'completed' && run.phase === 'finishing') {
            setSession(previous => applyResult(previous, response))
            end(run, 'completed')
          } else if (response.type === 'paused' && run.phase === 'pausing') {
            window.clearTimeout(run.wait)
            run.phase = 'paused'
            setPhase('paused')
          } else if (response.type === 'resumed' && run.phase === 'resuming') {
            window.clearTimeout(run.wait)
            run.phase = 'active'
            setPhase('active')
            watchAudio(run)
          } else if (response.type === 'stopped' && run.phase === 'stopping') {
            end(run, 'stopped')
          }
        }
      }
    } catch (cause) {
      fail(audioError(cause, mode))
    }
  }

  async function pauseReplay() {
    const run = current.current
    if (!run?.input || run.phase !== 'active') return
    run.phase = 'pausing'
    setPhase('pausing')
    window.clearTimeout(run.watchdog)
    waitForReply(run, 'Replay did not pause. Check the server and try again.')
    try {
      const position = await run.input.pause()
      if (current.current !== run || run.phase !== 'pausing') return
      setPausedAt(position)
      if (run.socket?.readyState !== WebSocket.OPEN) throw new Error('Connection lost while pausing replay.')
      run.socket.send(JSON.stringify({ type: 'pause' }))
    } catch (cause) {
      end(run, 'error', audioError(cause, 'replay'))
    }
  }

  async function resumeReplay() {
    const run = current.current
    if (!run?.input || run.phase !== 'paused') return
    run.phase = 'resuming'
    setPhase('resuming')
    waitForReply(run, 'Replay did not resume. Check the server and try again.')
    try {
      if (run.socket?.readyState !== WebSocket.OPEN) throw new Error('Connection lost while resuming replay.')
      run.socket.send(JSON.stringify({ type: 'resume' }))
      await run.input.resume()
    } catch (cause) {
      end(run, 'error', audioError(cause, 'replay'))
    }
  }

  function stop() {
    const run = current.current
    if (!run || run.phase === 'stopping') return
    if (run.phase !== 'active' || run.socket?.readyState !== WebSocket.OPEN) {
      end(run, 'stopped')
      return
    }
    run.phase = 'stopping'
    run.input?.close()
    window.clearTimeout(run.watchdog)
    setPhase('stopping')
    run.socket.send(JSON.stringify({ type: 'stop' }))
    waitForReply(run, 'The server did not confirm stop. Start a new session to reconnect.')
  }

  const readElapsed = useRef(() => current.current?.input?.elapsed() ?? 0).current
  return { phase, session, error, duration, pausedAt, episodeGap, settings, readElapsed, start, stop, pauseReplay, resumeReplay, reset }
}
