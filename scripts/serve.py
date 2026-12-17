#!/usr/bin/env python3
"""Static file server for the Gemma4-WebLLM smoke tests and the app's local
model source.

Serves a directory (default: the repo's parent, so the smoke page, node_modules
and dist/ are same-origin) on 127.0.0.1 with CORS headers — the Electron app
fetches the staged model package from its own origin, so without
Access-Control-Allow-Origin the model load fails cross-origin. Cache-Control is
disabled for the same reason the smoke runner clears caches: a rebuilt local
package must not be shadowed by the browser HTTP cache (web-llm keeps its own
CacheStorage).
"""

import argparse
import functools
import http.server
import os
import pathlib


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def log_message(self, fmt, *args):
        # Keep the console quiet during model loads (hundreds of shard requests).
        pass


def main():
    repo = pathlib.Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8912)
    parser.add_argument("--directory", default=str(repo.parent))
    args = parser.parse_args()
    directory = str(pathlib.Path(args.directory).resolve())
    handler = functools.partial(Handler, directory=directory)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"serving {directory} on http://127.0.0.1:{args.port} (CORS enabled)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
