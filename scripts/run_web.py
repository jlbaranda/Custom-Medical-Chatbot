"""Start the terminal chat on loopback, using the existing guarded pipeline."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import threading
import time
import webbrowser

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser(description="Local terminal-style medical chatbot")
    ap.add_argument("--model", choices=("openai/gpt-oss-20b", "openai/gpt-oss-120b"), default="openai/gpt-oss-20b")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--no-browser", action="store_true", help="Do not open the default browser")
    args = ap.parse_args()
    if not 1024 <= args.port <= 65535 or not 1 <= args.timeout <= 600:
        ap.error("Use a port from 1024 to 65535 and a timeout from 1 to 600 seconds.")
    if not os.environ.get("GROQ_API_KEY", "").strip():
        ap.exit(2, "GROQ_API_KEY is missing. Set it in this terminal before starting.\n")
    try:
        import uvicorn
        from local_chat.server import create_app
    except ImportError:
        ap.exit(2, "Install web dependencies: python -m pip install -r requirements-localhost.txt\n")
    url = f"http://127.0.0.1:{args.port}"
    print(f"Loading guarded medical models. Browser URL: {url}", flush=True)
    app = create_app(model=args.model, port=args.port, timeout=args.timeout)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port,
                                           workers=1, access_log=False, proxy_headers=False))
    stop = threading.Event()
    def open_when_ready():
        while not stop.wait(0.25):
            if server.started:
                webbrowser.open(url)
                return
    if not args.no_browser:
        threading.Thread(target=open_when_ready, daemon=True).start()
    try:
        server.run()
    finally:
        stop.set()
    if not server.started:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
