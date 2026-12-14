import { defineConfig } from '@playwright/test'

const url = 'http://127.0.0.1:8000'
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
  webServer: {
    command: 'python -B -m app',
    cwd: '../backend',
    url: `${url}/api/health`,
    timeout: 45_000,
    reuseExistingServer: !process.env.CI,
  },
})
