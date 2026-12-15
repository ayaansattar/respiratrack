import { expect, test, type Page, type WebSocketRoute } from '@playwright/test'
import { fileURLToPath } from 'node:url'

const fixture = (filename: string) => fileURLToPath(new URL(`../../../samples/${filename}`, import.meta.url))
const withoutSamples = process.env.PLAYWRIGHT_WITHOUT_SAMPLES === '1'

async function selectClusters(page: Page) {
  const recording = page.getByRole('combobox', { name: 'Replay recording' })
  if (withoutSamples) {
    await expect(recording).toHaveText('Choose a WAV file')
    await expect(page.getByRole('button', { name: 'Play recording' })).toBeDisabled()
    await page.getByLabel('Choose a local WAV file').setInputFiles(fixture('synthetic_cough_clusters.wav'))
  } else {
    await recording.selectOption('mixed')
    await expect(recording).toHaveValue('mixed')
    await recording.selectOption('clusters')
  }
}

const counters = (page: Page) => ['Coughs', 'Throat clears', 'Cough episodes'].map(
  label => page.locator(`output[aria-label="${label}"]`),
)

async function verifyCounts(page: Page, values: number[]) {
  for (const [i, field] of counters(page).entries()) await expect(field).toHaveText(String(values[i]))
}

test('desktop layout fits the presentation viewports', async ({ page }, testInfo) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'RespiraTrack' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Live microphone' })).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByRole('button', { name: 'Reset' })).toBeDisabled()
  await verifyCounts(page, [0, 0, 0])
  await expect(page.getByTestId('probability-cough')).toHaveText('—')
  await expect(page.getByText('No confirmed events yet')).toBeVisible()
  for (const [width, height] of [[1280, 720], [1440, 900], [1920, 1080]]) {
    await page.setViewportSize({ width, height })
    await expect.poll(() => page.evaluate(() => ({
      horizontal: document.documentElement.scrollWidth > innerWidth,
      vertical: document.documentElement.scrollHeight > innerHeight,
    }))).toEqual({ horizontal: false, vertical: false })
    await page.screenshot({ path: testInfo.outputPath(`idle-${width}.png`) })
  }
})

test('real replay plays audio, shows confirmed historical events, completes and resets', async ({ page }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  page.on('console', message => {
    if (message.type() === 'error') errors.push(message.text())
  })
  await page.addInitScript(() => {
    const connect = AudioNode.prototype.connect
    AudioNode.prototype.connect = function (this: AudioNode, ...args: unknown[]) {
      if (this instanceof AudioWorkletNode && args[0] === this.context.destination) {
        const analyser = this.context.createAnalyser()
        Reflect.apply(connect, this, [analyser])
        Object.assign(window, { testAudioOutput: analyser })
      }
      return Reflect.apply(connect, this, args)
    } as typeof connect
  })
  await page.goto('/')
  await page.getByRole('button', { name: 'Audio replay' }).click()
  await expect(page.getByRole('button', { name: 'Audio replay' })).toHaveAttribute('aria-pressed', 'true')
  const recording = page.getByRole('combobox', { name: 'Replay recording' })
  await selectClusters(page)
  await page.getByRole('button', { name: 'Play recording' }).click()
  await expect(page.getByText('Playing recording')).toBeVisible()
  await expect(recording).toBeDisabled()
  await expect(page.getByTestId('probability-background')).toHaveText(/^\d+%$/)
  await expect.poll(() => page.getByRole('progressbar', { name: 'Replay progress' }).getAttribute('value'))
    .not.toBe('0')
  await expect.poll(() => page.evaluate(() => {
    const analyser: AnalyserNode | undefined = Reflect.get(window, 'testAudioOutput')
    if (!analyser) return 0
    const samples = new Float32Array(analyser.fftSize)
    analyser.getFloatTimeDomainData(samples)
    return Math.max(...samples.map(Math.abs))
  })).toBeGreaterThan(0.001)
  await expect(counters(page)[0]).toHaveText('1', { timeout: 31_000 })
  await expect(page.getByRole('cell', { name: '00:24.60' })).toBeVisible()
  await page.getByRole('button', { name: 'Stop replay' }).click()
  const resume = page.getByRole('button', { name: 'Resume replay' })
  await expect(resume).toBeEnabled()
  const progress = page.getByRole('progressbar')
  const pausedAt = Number(await progress.getAttribute('value'))
  expect(pausedAt).toBeGreaterThan(25)
  // Verify that the audio clock stays frozen across multiple progress refreshes.
  await page.waitForTimeout(700)
  await expect(progress).toHaveAttribute('value', String(pausedAt))
  await verifyCounts(page, [1, 1, 0])
  await page.getByRole('button', { name: 'Resume replay' }).click()
  await expect(page.getByText('Playing recording')).toBeVisible()
  await expect.poll(async () => Number(await progress.getAttribute('value'))).toBeGreaterThan(pausedAt + 0.5)
  await expect(page.getByRole('cell', { name: '00:24.60' })).toBeVisible()
  await expect(counters(page)[2]).toHaveText('1', { timeout: 35_000 })
  await verifyCounts(page, [5, 1, 1])
  await expect(page.getByRole('cell', { name: '00:47.34' })).toBeVisible()
  await expect(page.getByRole('cell', { name: 'Confirmed', exact: true })).toBeVisible()
  for (const [width, height] of [[1280, 720], [1440, 900], [1920, 1080]]) {
    await page.setViewportSize({ width, height })
    await expect.poll(() => page.evaluate(() => ({
      horizontal: document.documentElement.scrollWidth > innerWidth,
      vertical: document.documentElement.scrollHeight > innerHeight,
    }))).toEqual({ horizontal: false, vertical: false })
    await page.screenshot({ path: testInfo.outputPath(`replay-${width}.png`) })
  }
  await expect(page.getByText('Replay complete', { exact: true })).toBeVisible({ timeout: 20_000 })
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '60')
  await expect(page.getByRole('button', { name: 'Play recording' })).toBeEnabled()
  expect(errors).toEqual([])
  await page.getByRole('button', { name: 'Reset' }).click()
  await verifyCounts(page, [0, 0, 0])
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '0')
  await expect(page.getByText('No confirmed events yet')).toBeVisible()
})

test('can pause and resume replay, switch modes and handle microphone permission denial', async ({ page }, testInfo) => {
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      throw new DOMException('Microphone permission denied for this test.', 'NotAllowedError')
    }
  })
  await page.goto('/')
  await page.getByRole('button', { name: 'Audio replay' }).click()
  if (withoutSamples) await selectClusters(page)
  await page.getByRole('button', { name: 'Play recording' }).click()
  await expect(page.getByTestId('probability-cough')).toHaveText(/^\d+%$/)
  await page.getByRole('button', { name: 'Stop replay' }).click()
  await expect(page.getByText('Replay paused')).toBeVisible()
  const progress = await page.getByRole('progressbar').getAttribute('value')
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', progress!)
  await page.getByRole('button', { name: 'Resume replay' }).click()
  await expect(page.getByText('Playing recording')).toBeVisible()
  await page.getByRole('button', { name: 'Live microphone' }).click()
  await verifyCounts(page, [0, 0, 0])
  await expect(page.getByRole('progressbar')).toHaveCount(0)
  await page.getByRole('button', { name: 'Start monitoring' }).click()
  await expect(page.getByRole('alert')).toContainText('Microphone access was denied')
  await expect(page.getByRole('button', { name: 'Start monitoring' })).toBeEnabled()
  await page.screenshot({ path: testInfo.outputPath('microphone-denied.png') })
})

test('simulated microphone is released after connection loss and a fresh session can start', async ({ page, context }) => {
  await context.grantPermissions(['microphone'])
  await page.addInitScript(() => {
    const get = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices)
    navigator.mediaDevices.getUserMedia = async constraints => {
      const stream = await get(constraints)
      Object.assign(window, { testTrack: stream.getAudioTracks()[0] })
      return stream
    }
  })
  let client: WebSocketRoute | undefined
  await page.routeWebSocket('**/ws', socket => {
    client = socket
    socket.connectToServer()
  })
  await page.goto('/')
  await page.getByRole('button', { name: 'Start monitoring' }).click()
  await expect(page.getByRole('status').filter({ hasText: 'Monitoring' })).toBeVisible()
  await expect(page.getByTestId('probability-background')).toHaveText(/^\d+%$/)
  await expect.poll(() => page.evaluate(() => Reflect.get(window, 'testTrack')?.readyState)).toBe('live')
  await client!.close({ code: 1011, reason: 'Simulated connection loss' })
  await expect(page.getByRole('alert')).toContainText('Connection to the inference server was lost')
  await expect.poll(() => page.evaluate(() => Reflect.get(window, 'testTrack')?.readyState)).toBe('ended')
  await page.getByRole('button', { name: 'Start monitoring' }).click()
  await expect(page.getByRole('status').filter({ hasText: 'Monitoring' })).toBeVisible()
  await expect(page.getByTestId('probability-background')).toHaveText(/^\d+%$/)
  await page.getByRole('button', { name: 'Reset' }).click()
  await expect.poll(() => page.evaluate(() => Reflect.get(window, 'testTrack')?.readyState)).toBe('ended')
  await expect(page.getByTestId('probability-background')).toHaveText('—')
  await verifyCounts(page, [0, 0, 0])
})

test('local WAV selection validates input and supports replay', async ({ page, browserName }) => {
  test.skip(browserName !== 'chromium')
  await page.goto('/')
  await page.getByRole('button', { name: 'Audio replay' }).click()
  const fileInput = page.getByLabel('Choose a local WAV file')
  await fileInput.setInputFiles({ name: 'bad.wav', mimeType: 'audio/wav', buffer: Buffer.from('invalid') })
  await page.getByRole('button', { name: 'Play recording' }).click()
  await expect(page.getByRole('alert')).toContainText('Choose a valid PCM WAV file')
  await fileInput.setInputFiles(fixture('synthetic_mixed_speech.wav'))
  await page.getByRole('button', { name: 'Play recording' }).click()
  await expect(page.getByText('Playing recording')).toBeVisible()
  await expect(page.getByTestId('probability-background')).toHaveText(/^\d+%$/)
  await page.getByRole('button', { name: 'Stop replay' }).click()
  await expect(page.getByText('Replay paused')).toBeVisible()
  await page.getByRole('button', { name: 'Reset' }).click()
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '0')
  await expect(page.getByRole('button', { name: 'Play recording' })).toBeEnabled()
})
