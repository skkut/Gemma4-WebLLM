// Headless-ish Electron runner for the Gemma 4 vision smoke test page.
//
// Loads vision.html in an Electron window (the same Chromium/WebGPU stack the
// packaged app uses), waits for the page's final "Done." line, prints the full
// log, and exits 0 (all checks passed) or 1.
//
// Prereqs (from the repo root):
//   npm install                # @mlc-ai/web-llm in node_modules
//   pwsh scripts/serve.ps1     # http.server on :8912, serves the repo's parent
//   dist/gemma-4-E2B-it-vision-q4f16_1-MLC/ built and copied into dist/
//
// Usage (from the repo root):
//   npx electron smoke-test/run-electron.cjs [page.html] [extra-query]
//
// NOTE: if ELECTRON_RUN_AS_NODE is set in the invoking shell, Electron exits
// silently; unset it first (PowerShell: $env:ELECTRON_RUN_AS_NODE = $null).

const { app, BrowserWindow, session } = require('electron');
const path = require('path');

const page = process.argv[2] || 'vision.html';
const extra = process.argv[3] ? `?${process.argv[3]}` : '';
const repoDir = path.basename(path.resolve(__dirname, '..'));
const URL = `http://localhost:8912/${encodeURIComponent(repoDir)}/smoke-test/${page}${extra}`;

app.whenReady().then(async () => {
  await session.defaultSession.clearCache();
  // web-llm caches model config/weights/wasm in CacheStorage keyed by URL, so
  // clear it too — otherwise a rebuilt local package is shadowed by the cache.
  await session.defaultSession.clearStorageData({ storages: ['cachestorage'] });
  await new Promise((r) => setTimeout(r, 500));
  start();
});
const TIMEOUT_MS = 30 * 60 * 1000;

// Mirror the app's AI GPU preference (electron/main.mjs).
app.commandLine.appendSwitch('force_high_performance_gpu');
app.commandLine.appendSwitch('enable-logging');

const done = (code, logText) => {
  console.log('--- smoke log ---');
  console.log(logText);
  console.log('--- end ---');
  app.exit(code);
};

function start() {
  const win = new BrowserWindow({
    width: 1280,
    height: 900,
    show: false,
    webPreferences: { backgroundThrottling: false },
  });

  win.webContents.on('console-message', (_e, _level, message) => {
    console.log('[page]', message);
  });
  win.webContents.on('did-fail-load', (_e, code, desc) => {
    console.error('[load failed]', code, desc);
    done(1, 'did-fail-load');
  });

  win.loadURL(URL);

  const started = Date.now();
  const poll = setInterval(async () => {
    if (Date.now() - started > TIMEOUT_MS) {
      clearInterval(poll);
      console.error('[timeout] smoke test did not finish');
      let pageLog = 'TIMEOUT';
      try {
        pageLog = await win.webContents.executeJavaScript(
          'document.getElementById("log")?.textContent ?? ""',
        );
      } catch (e) { /* window gone */ }
      done(2, `TIMEOUT — page log so far:\n${pageLog}`);
      return;
    }
    try {
      const text = await win.webContents.executeJavaScript(
        'document.getElementById("log")?.textContent ?? ""',
      );
      if (text.includes('Done.')) {
        clearInterval(poll);
        const summary = /(\d+)\/(\d+) checks passed/.exec(text);
        const fail =
          /\[FAIL\]|\[unhandled (error|rejection)\]|\[ERROR\]/.test(text) ||
          (summary !== null && Number(summary[1]) < Number(summary[2]));
        done(fail ? 1 : 0, text);
      } else if (/\[FAIL\]|\[unhandled (error|rejection)\]|\[ERROR\]/.test(text)) {
        clearInterval(poll);
        done(1, text);
      }
    } catch (e) { /* page still loading */ }
  }, 2000);
}
