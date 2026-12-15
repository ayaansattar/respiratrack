import { defineConfig } from '@playwright/test'

const target = process.env.PLAYWRIGHT_TARGET_URL
const url = target ?? 'http://127.0.0.1:8000'
if (!['127.0.0.1', 'localhost'].includes(new URL(url).hostname)) {
  throw new Error('Run the integration suite on loopback. The tests use repository audio fixtures.')
}
export default defineConfig({
  testDir: './tests',
  testMatch: '**/*.spec.ts',
  timeout: 85_000,
  expect: { timeout: 8_000 },
  use: {
    baseURL: url,
    viewport: { width: 1440, height: 900 },
    browserName: 'chromium',
    channel: process.env.PLAYWRIGHT_CHANNEL,
    launchOptions: { args: ['--use-fake-device-for-media-stream'] },
    trace: 'retain-on-failure',
  },
  webServer: target ? undefined : {
    command: 'python -B -m app',
    cwd: '../backend',
    url: `${url}/api/health`,
    timeout: 45_000,
    reuseExistingServer: !process.env.CI,
  },
})
