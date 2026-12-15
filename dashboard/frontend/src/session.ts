export const CLASSES = [
  { id: 'cough', name: 'Cough', color: '#257DE0' },
  { id: 'throat_clear', name: 'Throat clear', color: '#F47230' },
  { id: 'speech', name: 'Speech', color: '#00B894' },
  { id: 'background', name: 'Background', color: '#8A8A8A' },
] as const

export type Label = typeof CLASSES[number]['id']
export type Mode = 'live' | 'replay'
export type Phase = 'idle' | 'starting' | 'active' | 'pausing' | 'paused' | 'resuming' | 'finishing' | 'stopping' | 'stopped' | 'completed' | 'error'
export type Counts = Record<'cough' | 'throat_clear' | 'episodes', number>
export type Probabilities = Record<Label, number>
export type RespiratoryEvent = {
  label: 'cough' | 'throat_clear'
  time_s: number
  end_s: number
  p: number
  episode_started?: boolean
}
type Result = { time_s: number; counts: Counts; new_events: RespiratoryEvent[] }
export type Update = Result & { type: 'update'; session_id: string; sequence: number; probs: Probabilities | null; level_db: number }
export type Completed = Result & { type: 'completed'; session_id: string; padding_s: number }
export type Response =
  | { type: 'ready'; protocol: number; sample_rate: number; chunk_samples: number; encoding: string; episode_gap_s: number }
  | { type: 'started' | 'stopped' | 'paused' | 'resumed'; session_id: string }
  | { type: 'error'; code: string; message: string }
  | Update | Completed

export type Point = { time: number; db: number }
export const WINDOW = 15
const EVENT_LIMIT = 64

export function newSession() {
  return {
    id: null as string | null,
    sequence: 0,
    counts: { cough: 0, throat_clear: 0, episodes: 0 } as Counts,
    points: [] as Point[],
    events: [] as RespiratoryEvent[],
    probabilities: null as Probabilities | null,
    time: 0,
  }
}

export type Session = ReturnType<typeof newSession>
export const eventKey = (event: RespiratoryEvent) => `${event.label}:${event.time_s}`

export function applyResult(state: Session, result: Update | Completed): Session {
  if (result.session_id !== state.id || (result.type === 'update' && result.sequence <= state.sequence)) {
    return state
  }
  let events = state.events
  if (result.new_events.length) {
    const unique = new Map(events.map(event => [eventKey(event), event]))
    for (const event of result.new_events) {
      if (!unique.has(eventKey(event))) unique.set(eventKey(event), event)
    }
    events = [...unique.values()].sort((a, b) => a.time_s - b.time_s).slice(-EVENT_LIMIT)
  }
  const base = { ...state, time: result.time_s, counts: result.counts, events }
  if (result.type === 'completed') return base
  return {
    ...base,
    sequence: result.sequence,
    probabilities: result.probs ?? state.probabilities,
    points: [...state.points, { time: result.time_s, db: result.level_db }].slice(-152),
  }
}

export function formatTime(seconds: number, precision: 0 | 2 = 0) {
  const units = precision === 2 ? Math.round(seconds * 100) : Math.floor(seconds)
  const scale = precision === 2 ? 100 : 1
  const whole = Math.floor(units / scale)
  const clock = `${String(Math.floor(whole / 60)).padStart(2, '0')}:${String(whole % 60).padStart(2, '0')}`
  return precision === 2 ? `${clock}.${String(units % 100).padStart(2, '0')}` : clock
}

export const percent = (chance: number) => `${Math.round(chance * 100)}%`

export const SAMPLES = [
  { id: 'clusters', name: 'Cough clusters' },
  { id: 'mixed', name: 'Mixed speech' },
  { id: 'noisy', name: 'Noisy recording' },
] as const

export type Recording = typeof SAMPLES[number]['id'] | File

export function inferenceSocketUrl(pageUrl: string) {
  const url = new URL('/ws', pageUrl)
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
  return url
}
