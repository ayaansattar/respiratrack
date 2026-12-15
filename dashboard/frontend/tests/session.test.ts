import { describe, expect, it } from 'vitest'
import { applyResult, formatTime, inferenceSocketUrl, newSession, percent, type Update } from '../src/session'

it('uses the current origin and upgrades HTTPS to WSS', () => {
  expect(inferenceSocketUrl('https://demo.onrender.com/replay').href).toBe('wss://demo.onrender.com/ws')
  expect(inferenceSocketUrl('http://127.0.0.1:8170/session').href).toBe('ws://127.0.0.1:8170/ws')
})

const base = {
  type: 'update',
  session_id: 'current',
  sequence: 1,
  counts: { cough: 2, throat_clear: 1, episodes: 1 },
  level_db: -40,
  time_s: 42,
  probs: { cough: 0.817, throat_clear: 0.113, speech: 0.04, background: 0.03 },
  new_events: [{ label: 'cough', time_s: 40.47, end_s: 40.6, p: 0.88, episode_started: true }],
} satisfies Update

describe('session data', () => {
  it('starts empty and resets every session field', () => {
    const initial = newSession()
    expect(initial).toEqual({
      id: null, sequence: 0, time: 0, counts: { cough: 0, throat_clear: 0, episodes: 0 },
      points: [], events: [], probabilities: null,
    })
    const during = applyResult({ ...initial, id: 'current' }, base)
    expect(newSession()).toEqual(initial)
    expect(during.counts).toEqual(base.counts)
  })

  it('preserves the last classification on null updates', () => {
    const before = applyResult({ ...newSession(), id: 'current' }, base)
    const after = applyResult(before, { ...base, sequence: 2, probs: null })
    expect(after.probabilities).toBe(before.probabilities)
    expect(percent(after.probabilities!.cough)).toBe('82%')
    expect(percent(0)).toBe('0%')
    expect(percent(0.998)).toBe('100%')
  })

  it('deduplicates events and keeps their actual historical timestamp', () => {
    const before = applyResult({ ...newSession(), id: 'current' }, base)
    const after = applyResult(before, { ...base, sequence: 2, time_s: 42.1 })
    expect(after.events).toEqual(base.new_events)
    expect(after.events[0].time_s).toBe(40.47)
    expect(after.points.at(-1)?.time).toBe(42.1)
    expect(formatTime(after.events[0].time_s, 2)).toBe('00:40.47')
    expect(formatTime(59.999, 2)).toBe('01:00.00')
    expect(formatTime(59.999)).toBe('00:59')
  })

  it('ignores old sockets and duplicate or out-of-order updates', () => {
    const before = applyResult({ ...newSession(), id: 'current' }, { ...base, sequence: 12 })
    expect(applyResult(before, base)).toBe(before)
    expect(applyResult(before, { ...base, sequence: 12 })).toBe(before)
    expect(applyResult(before, { ...base, sequence: 13, session_id: 'old' })).toBe(before)
    expect(applyResult(newSession(), base)).toEqual(newSession())
  })

  it('retains bounded history and excludes finalization padding', () => {
    let state = { ...newSession(), id: 'current' } as ReturnType<typeof newSession>
    for (let i = 1; i <= 500; i++) {
      state = applyResult(state, { ...base, sequence: i, time_s: i / 10, new_events: [{ ...base.new_events[0], time_s: i / 10 }] })
    }
    expect(state.points).toHaveLength(152)
    expect(state.events).toHaveLength(64)
    const completed = applyResult(state, {
      type: 'completed', session_id: 'current', counts: state.counts, new_events: [], time_s: 50, padding_s: 1.7,
    })
    expect(completed.time).toBe(50)
    expect(completed.points).toBe(state.points)
    expect(completed.probabilities).toBe(state.probabilities)
  })
})
