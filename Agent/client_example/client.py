#!/usr/bin/env python3
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import os


WEB = Path(__file__).resolve().parent / "web"
os.chdir(WEB)
print("Open http://127.0.0.1:8766", flush=True)
ThreadingHTTPServer(("127.0.0.1", 8766), SimpleHTTPRequestHandler).serve_forever()
