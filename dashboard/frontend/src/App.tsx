import { useEffect, useState, type ReactNode } from 'react'
import {
  Activity, AudioLines, ChartNoAxesColumnIncreasing, CircleAlert, Clock3, FileAudio,
  Info, List, Mic, Play, RotateCcw, Square, Waves,
} from 'lucide-react'
import { CLASSES, SAMPLES, eventKey, formatTime, percent, type Mode, type Phase, type Recording } from './session'
import { Timeline } from './Timeline'
import { hasSession, useMonitor } from './useMonitor'

const STATUS: Record<Phase, string> = {
  idle: 'Ready',
  starting: 'Starting session',
  active: 'Monitoring',
  pausing: 'Pausing replay',
  paused: 'Replay paused',
  resuming: 'Resuming replay',
  finishing: 'Confirming events',
  stopping: 'Stopping',
  stopped: 'Stopped',
  completed: 'Replay complete',
  error: 'Attention needed',
}
function Clock({ phase, time, read, duration = 0, progress = false }: {
  phase: Phase; time: number; read: () => number; duration?: number; progress?: boolean
}) {
  const [liveTime, setLiveTime] = useState(0)
  useEffect(() => {
    if (phase !== 'active') return
    const timer = window.setInterval(() => setLiveTime(read()), 100)
    return () => window.clearInterval(timer)
  }, [phase, read])
  const elapsed = phase === 'active' || phase === 'pausing'
    ? Math.max(liveTime, time)
    : (phase === 'finishing' ? duration : time)
  if (progress) {
    return (
      <div className="playback">
        <progress aria-label="Replay progress" value={Math.min(elapsed, duration)} max={duration || 1} />
        <span>{formatTime(elapsed)} <span className="muted">/ {duration ? formatTime(duration) : '—'}</span></span>
      </div>
    )
  }
  return <span className="clock" aria-label="Session elapsed time"><Clock3 size={16} />{formatTime(elapsed)}</span>
}

function Metric({ label, value, detail, icon, variant }: {
  label: string; value: number; detail: string; icon: ReactNode; variant: string
}) {
  return (
    <section className={`panel metric ${variant}`} aria-label={label}>
      <div className="metric-main">
        <h2>{label}</h2>
        <output aria-label={label}>{value}</output>
        <p>{detail}</p>
      </div>
      <span className="metric-icon" aria-hidden="true">{icon}</span>
    </section>
  )
}

export default function App() {
  const [mode, setMode] = useState<Mode>('live')
  const [preferred, setPreferred] = useState<Recording | null>(null)
  const [available, setAvailable] = useState<string[] | null>(null)
  const monitor = useMonitor()
  const { session, phase, duration, pausedAt, settings } = monitor
  const active = hasSession(phase)
  const canResume = phase === 'paused' || phase === 'resuming'
  const isLive = mode === 'live'
  const sampleOptions = SAMPLES.filter(sample => available?.includes(sample.id))
  const selected = preferred && (typeof preferred !== 'string' || available?.includes(preferred))
    ? preferred : (sampleOptions[0]?.id ?? null)
  const clockTime = canResume || phase === 'pausing' ? Math.max(session.time, pausedAt) : session.time
  const shownStatus = !isLive && phase === 'active' ? 'Playing recording' : STATUS[phase]

  useEffect(() => {
    if (mode !== 'replay') return
    const abort = new AbortController()
    async function discoverSamples() {
      try {
        const response = await fetch('/api/samples', { signal: abort.signal, cache: 'no-store' })
        const catalog = response.ok ? (await response.json()).samples : []
        if (!abort.signal.aborted) setAvailable(Array.isArray(catalog) ? catalog : [])
      } catch {
        if (!abort.signal.aborted) setAvailable([])
      }
    }
    void discoverSamples()
    return () => abort.abort()
  }, [mode])

  function selectMode(next: Mode) {
    if (next === mode) return
    monitor.reset()
    setMode(next)
  }

  function selectRecording(next: Recording) {
    monitor.reset()
    setPreferred(next)
  }

  return (
    <>
      <header className="site-header">
        <div className="shell masthead">
          <div className="brand">
            <span className="brand-icon"><Activity aria-hidden="true" size={25} strokeWidth={2} /></span>
            <div>
              <h1>RespiraTrack</h1>
              <p>Real-time respiratory acoustic monitoring</p>
            </div>
          </div>
          <div className="session-indicators">
            <span className={`status ${phase}`} role="status">
              <i />{shownStatus}
            </span>
            <span className="header-rule" />
            <Clock key={session.id ?? 'idle'} phase={phase} time={clockTime} read={monitor.readElapsed} duration={duration} />
          </div>
        </div>
      </header>

      <main className="shell dashboard">
        <div className={`panel toolbar${isLive ? '' : ' replay-toolbar'}`}>
          <div className="modes" role="group" aria-label="Monitoring mode">
            <button type="button" aria-pressed={isLive} onClick={() => selectMode('live')}><Mic size={17} /> Live microphone</button>
            <button type="button" aria-pressed={!isLive} onClick={() => selectMode('replay')}><FileAudio size={17} /> Audio replay</button>
          </div>
          <div className="source-summary">
            {isLive ? (
              <span title={settings ? `Microphone: ${settings.deviceRate ? settings.deviceRate / 1000 + ' kHz' : 'rate unavailable'} · ${settings.channelCount ?? '?'} channels` : undefined}>
                {settings ? `${settings.contextRate / 1000} kHz capture · ${settings.processing ? 'device processing enabled' : '16 kHz inference'}` : 'Streams your microphone audio for analysis'}
              </span>
            ) : (
              <>
                <select aria-label="Replay recording" disabled={active || !sampleOptions.length} value={typeof selected === 'string' ? selected : selected ? 'local' : ''}
                  onChange={event => {
                    const sample = sampleOptions.find(item => item.id === event.target.value)
                    if (sample) selectRecording(sample.id)
                  }}>
                  {!selected && <option value="">{available === null ? 'Loading samples…' : 'Choose a WAV file'}</option>}
                  {sampleOptions.map(sample => <option value={sample.id} key={sample.id}>{sample.name}</option>)}
                  {selected && typeof selected !== 'string' && <option value="local">{selected.name}</option>}
                </select>
                <label className={`load-file ${active ? 'disabled' : ''}`}>
                  <input className="sr-only" type="file" accept=".wav,audio/wav" disabled={active} aria-label="Choose a local WAV file"
                    onChange={event => {
                      const file = event.target.files?.[0]
                      if (file) selectRecording(file)
                      event.target.value = ''
                    }} />
                  <span>Open WAV</span>
                </label>
              </>
            )}
          </div>
          <div className="actions">
            <button className="button reset-button" type="button" onClick={monitor.reset}
              disabled={phase === 'idle'} title="Clear results and end the current session">
              <RotateCcw size={16} /> Reset
            </button>
            {active && !canResume ? (
              <button className="button stop-button" type="button"
                disabled={phase === 'stopping' || phase === 'pausing' || phase === 'finishing'}
                onClick={!isLive && phase === 'active' ? monitor.pauseReplay : monitor.stop}>
                <Square size={15} fill="currentColor" /> Stop {isLive ? 'monitoring' : 'replay'}
              </button>
            ) : (
              <button className="button start-button" type="button" disabled={phase === 'resuming' || (!isLive && !selected)}
                onClick={canResume ? monitor.resumeReplay : () => void monitor.start(mode, selected)}>
                <Play size={15} fill="currentColor" />{canResume ? 'Resume replay' : isLive ? 'Start monitoring' : 'Play recording'}
              </button>
            )}
          </div>
          {!isLive && <Clock key={session.id ?? 'idle'} phase={phase} time={clockTime} read={monitor.readElapsed} duration={duration} progress />}
        </div>

        {monitor.error && <div className="error-banner" role="alert"><CircleAlert size={18} />{monitor.error}</div>}

        <section className="metrics" aria-label="Confirmed event counts">
          <Metric label="Coughs" value={session.counts.cough} detail="Confirmed cough events" icon={<AudioLines size={22} />} variant="cough" />
          <Metric label="Throat clears" value={session.counts.throat_clear} detail="Confirmed throat clears" icon={<Waves size={22} />} variant="throat" />
          <Metric label="Cough episodes" value={session.counts.episodes}
            detail={`2+ coughs with gaps of ${monitor.episodeGap ?? 2} s or less`} icon={<Activity size={22} />} variant="episode" />
        </section>

        <div className="analysis-grid">
          <Timeline points={session.points} events={session.events} time={session.time} />
          <section className="panel classification" aria-labelledby="classification-title">
            <div className="panel-heading">
              <h2 id="classification-title"><ChartNoAxesColumnIncreasing size={18} /> Current classification</h2>
            </div>
            <p className="classification-note">Probabilities for the latest 1 s audio window</p>
            <div className="bars">
              {CLASSES.map(kind => {
                const value = session.probabilities?.[kind.id]
                return (
                  <div className="bar-row" key={kind.id}>
                    <div className="bar-label"><span><i style={{ background: kind.color }} />{kind.name}</span>
                      <span data-testid={`probability-${kind.id}`}>{value === undefined ? '—' : percent(value)}</span>
                    </div>
                    <div className="bar-track">
                      <div style={{ width: `${(value ?? 0) * 100}%`, background: kind.color }} />
                    </div>
                  </div>
                )
              })}
            </div>
            <div className="probability-note">{session.probabilities ? 'Events are confirmed separately' : 'Waiting for the first audio window'}</div>
          </section>
        </div>

        <section className="panel event-log" aria-labelledby="event-title">
          <div className="panel-heading">
            <h2 id="event-title"><List size={19} /> Recent events</h2>
            <span className="muted">Confirmed detections</span>
          </div>
          {session.events.length ? (
            <div className="table-scroll" tabIndex={0} aria-label="Scrollable confirmed event list">
              <table>
                <thead><tr><th scope="col">Time</th><th scope="col">Event</th><th scope="col">Model confidence</th><th scope="col">Episode</th></tr></thead>
                <tbody>{[...session.events].reverse().map(event => (
                  <tr key={eventKey(event)}>
                    <td>{formatTime(event.time_s, 2)}</td>
                    <td><span className="event-name"><i className={event.label === 'cough' ? 'cough-key' : 'throat-key'} />
                      {event.label === 'cough' ? 'Cough' : 'Throat clear'}</span></td>
                    <td>{percent(event.p)}</td>
                    <td>{event.episode_started ? <span className="episode-tag"><i className="episode-key" /> Confirmed</span> : '—'}</td>
                  </tr>
                ))}</tbody>
              </table>
            </div>
          ) : (
            <div className="log-empty"><span>No confirmed events yet</span><small>Coughs and throat clears will appear here as they’re confirmed.</small></div>
          )}
        </section>

        <footer className="dashboard-footer">
          <span><Info size={15} /> Event confirmation typically takes 1–1.5 s.</span>
          <span>CS328 research prototype · Audio processed in memory</span>
        </footer>
      </main>
    </>
  )
}
