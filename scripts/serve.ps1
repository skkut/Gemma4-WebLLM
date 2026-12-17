# Serve the repo's parent directory for the smoke tests and as the local model
# source for the app's vision dev tester.
# The pages import @mlc-ai/web-llm from the repo's node_modules (run
# `npm install` first) and load the locally staged model from dist/, so the
# page, node_modules and dist just need to be same-origin:
#   http://localhost:8912/<repo-folder>/smoke-test/vision.html
#   http://localhost:8912/<repo-folder>/node_modules/@mlc-ai/web-llm/lib/index.js
#   http://localhost:8912/<repo-folder>/dist/model/resolve/main/...
# CORS headers are enabled so the Electron app (a different origin) can fetch
# the model package from here too.
#
# Port 8912 is arbitrary but must match smoke-test/run-electron.cjs and the
# GEMMA4_VISION_MODEL_URL constant. Stop with Ctrl+C.

param([int]$Port = 8912)
$repo = Split-Path -Parent $PSScriptRoot
$root = Split-Path -Parent $repo
python (Join-Path $PSScriptRoot "serve.py") --port $Port --directory "$root"
