import { useEffect, useRef, useState } from 'react'
import { AudioInput, audioError } from './audio'
import { applyResult, newSession, type Mode, type Phase, type Recording, type Response } from './session'

const BACKLOG = 8
type Run = {
  abort: AbortController
  input?: AudioInput
  socket?: WebSocket
  wait?: number
  watchdog?: number
  id?: string
  sent: number
  received: number
  phase: 'starting' | 'active' | 'finishing' | 'stopping'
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
  const [episodeGap, setEpisodeGap] = useState<number>()
  const [settings, setSettings] = useState<AudioInput['settings']>()

  useEffect(() => {
    const cleanup = () => {
      const run = current.current
      current.current = null
      dispose(run)
    }
    const restore = (event: PageTransitionEvent) => {
      if (event.persisted) setPhase(previous => ['starting', 'active', 'finishing', 'stopping'].includes(previous) ? 'stopped' : previous)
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
    setSettings(undefined)
    setPhase('idle')
  }

  function waitForReply(run: Run, message: string) {
    window.clearTimeout(run.wait)
    run.wait = window.setTimeout(() => end(run, 'error', message), 10_000)
  }

  async function start(mode: Mode, recording: Recording) {
    if (current.current) return
    const run: Run = { abort: new AbortController(), phase: 'starting', sent: 0, received: 0 }
    current.current = run
    setSession(newSession())
    setError('')
    setDuration(0)
    setSettings(undefined)
    setPhase('starting')
    const fail = (message: string) => end(run, 'error', message)
    const overload = () => fail('Audio is arriving faster than inference can keep up. Close other busy apps and start again.')
    try {
      const input = new AudioInput(mode)
      run.input = input
      await input.prepare(recording, run.abort.signal, fail)
      if (current.current !== run) return
      setDuration(input.duration)
      setSettings(input.settings)

      const url = new URL('/ws', window.location.href)
      url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
      const socket = new WebSocket(url)
      run.socket = socket
      waitForReply(run, 'The dashboard server did not respond. Check that it is running, then start again.')
      socket.onclose = () => fail('Connection to the dashboard server was lost. Check the server and start a new session.')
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
          socket.send(JSON.stringify({ type: 'start', mode }))
        } else if (response.type === 'started' && run.phase === 'starting') {
          window.clearTimeout(run.wait)
          run.id = response.session_id
          setSession({ ...newSession(), id: run.id })
          run.phase = 'active'
          setPhase('active')
          try {
            input.start(message => {
              if (current.current !== run || run.phase !== 'active') return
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
                run.watchdog = window.setTimeout(() => fail('Audio input stopped. Check the device and start again.'), 3_000)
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
            run.watchdog = window.setTimeout(() => fail('Audio input did not start. Check the device and try again.'), 3_000)
          } catch (cause) {
            fail(audioError(cause, mode))
          }
        } else if ('session_id' in response && response.session_id === run.id) {
          if (response.type === 'update') {
            run.received = Math.max(run.received, response.sequence)
            setSession(previous => applyResult(previous, response))
          } else if (response.type === 'completed' && run.phase === 'finishing') {
            setSession(previous => applyResult(previous, response))
            end(run, 'completed')
          } else if (response.type === 'stopped' && run.phase === 'stopping') {
            end(run, 'stopped')
          }
        }
      }
    } catch (cause) {
      fail(audioError(cause, mode))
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
  return { phase, session, error, duration, episodeGap, settings, readElapsed, start, stop, reset }
}
