import { useEffect, useRef } from 'react'
import { Activity } from 'lucide-react'
import { CLASSES, WINDOW, formatTime, type Point, type RespiratoryEvent } from './session'

function draw(canvas: HTMLCanvasElement, points: Point[], events: RespiratoryEvent[], time: number) {
  const context = canvas.getContext('2d')
  if (!context) return
  const { width, height } = canvas.getBoundingClientRect()
  if (width < 1 || height < 1) return
  const scale = window.devicePixelRatio || 1
  const pixelsWide = Math.round(width * scale)
  const pixelsHigh = Math.round(height * scale)
  if (canvas.width !== pixelsWide || canvas.height !== pixelsHigh) {
    canvas.width = pixelsWide
    canvas.height = pixelsHigh
  }
  context.setTransform(scale, 0, 0, scale, 0, 0)
  context.clearRect(0, 0, width, height)

  const start = Math.max(0, time - WINDOW)
  const left = 53
  const right = width - 26
  const top = 16
  const bottom = height - 30
  const x = (t: number) => left + (t - start) / WINDOW * (right - left)
  const y = (db: number) => top + Math.min(90, Math.max(0, -db)) / 90 * (bottom - top)

  context.font = '12px system-ui'
  context.fillStyle = '#8c9eb5'
  context.strokeStyle = '#263249'
  context.lineWidth = 1
  context.textAlign = 'right'
  context.textBaseline = 'middle'
  for (const db of [0, -20, -40, -60, -80]) {
    const line = y(db)
    context.beginPath()
    context.moveTo(left, line)
    context.lineTo(right, line)
    context.stroke()
    context.fillText(String(db).replace('-', '−'), left - 10, line)
  }

  context.textAlign = 'center'
  context.textBaseline = 'top'
  const tick = width > 420 ? 3 : 5
  for (let t = Math.ceil(start / tick) * tick; t <= start + WINDOW + 0.001; t += tick) {
    const line = x(t)
    context.beginPath()
    context.moveTo(line, top)
    context.lineTo(line, bottom)
    context.stroke()
    context.fillText(formatTime(t), line, bottom + 10)
  }

  if (points.length === 0) return
  context.save()
  context.beginPath()
  context.rect(left - 0.5, top - 8, right - left + 1, bottom - top + 12)
  context.clip()

  const trace = new Path2D()
  points.forEach((point, index) => {
    if (index === 0) trace.moveTo(x(point.time), y(point.db))
    else trace.lineTo(x(point.time), y(point.db))
  })
  const area = new Path2D(trace)
  area.lineTo(x(points.at(-1)!.time), bottom)
  area.lineTo(x(points[0].time), bottom)
  area.closePath()
  context.fillStyle = '#55c9c515'
  context.fill(area)
  context.strokeStyle = '#67dcd5'
  context.lineWidth = 2
  context.lineJoin = 'round'
  context.stroke(trace)

  for (const event of events) {
    if (event.time_s < start || event.time_s > start + WINDOW) continue
    const markerX = x(event.time_s)
    const rightIndex = points.findIndex(point => point.time >= event.time_s)
    const after = rightIndex < 0 ? points.at(-1)! : points[rightIndex]
    const before = rightIndex < 1 ? after : points[rightIndex - 1]
    const share = after === before ? 0 : (event.time_s - before.time) / (after.time - before.time)
    const markerY = Math.min(bottom - 8, Math.max(top + 8, y(before.db + share * (after.db - before.db))))
    const color = event.label === 'cough' ? CLASSES[0].color : CLASSES[1].color
    context.strokeStyle = color
    context.fillStyle = color
    context.lineWidth = 1.5
    context.setLineDash([3, 4])
    context.beginPath()
    context.moveTo(markerX, markerY + 7)
    context.lineTo(markerX, bottom)
    context.stroke()
    context.setLineDash([])
    if (event.episode_started) {
      context.beginPath()
      context.arc(markerX, markerY, 9, 0, Math.PI * 2)
      context.stroke()
    }
    context.beginPath()
    if (event.label === 'cough') context.arc(markerX, markerY, 4.5, 0, Math.PI * 2)
    else context.rect(markerX - 4, markerY - 4, 8, 8)
    context.fill()
  }
  context.restore()
}

export function Timeline({ points, events, time }: { points: Point[]; events: RespiratoryEvent[]; time: number }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const latest = useRef({ points, events, time })
  useEffect(() => {
    latest.current = { points, events, time }
    if (canvas.current) draw(canvas.current, points, events, time)
  }, [points, events, time])

  useEffect(() => {
    const element = canvas.current
    if (!element) return
    const observer = new ResizeObserver(() => {
      const { points, events, time } = latest.current
      draw(element, points, events, time)
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  return (
    <section className="panel timeline" aria-labelledby="timeline-title">
      <div className="panel-heading">
        <h2 id="timeline-title"><Activity size={18} /> Audio activity</h2>
        <span className="muted">Last {WINDOW} seconds</span>
      </div>
      <div className="chart">
        <span className="chart-unit">dBFS</span>
        <canvas ref={canvas} aria-label="Audio loudness in dBFS over session time with confirmed event markers" role="img" />
        {points.length === 0 && <div className="plot-empty">Audio activity will appear here</div>}
      </div>
      <div className="legend" aria-label="Chart legend">
        <span><i className="signal-key" /> Loudness</span>
        <span><i className="cough-key" /> Cough</span>
        <span><i className="throat-key" /> Throat clear</span>
        <span><i className="episode-key" /> Episode confirmed</span>
      </div>
    </section>
  )
}
