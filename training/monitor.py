"""Read-only local console for the native pilot."""

import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

status = {}


def poll(name, host, port, script):
    args = [
        "ssh",
        "-q",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "IdentitiesOnly=yes",
        "-i",
        str(Path.home() / ".ssh/id_ed25519"),
        "-p",
        str(port),
        host,
        script,
    ]
    while True:
        try:
            r = subprocess.run(
                args, check=False, capture_output=True, text=True, timeout=22
            )
            if r.returncode == 0:
                status[name] = r.stdout
        except (OSError, subprocess.TimeoutExpired):
            pass
        if Path("data/archive/native/thinking.html").exists():
            return
        time.sleep(20)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        raw = self.path == "/log"
        self.send_header(
            "Content-Type", ("text/plain" if raw else "text/html") + "; charset=utf-8"
        )
        self.end_headers()
        text = "\n".join(k + "\n" + v for k, v in status.copy().items())
        for p in Path("data/archive/native").glob("*/*.jsonl"):
            with p.open() as f:
                text += f"\n{p.name}  {sum(1 for _ in f)}"
        self.wfile.write(
            text.encode()
            if raw
            else b"""<title>Live GPU monitor</title><style>body{background:#101718;color:#c0edd7;padding:18px}pre{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55}</style><pre>Loading</pre><script>async function update(){document.querySelector('pre').textContent=await (await fetch('/log',{cache:'no-store'})).text()} update();setInterval(update,4000)</script>"""
        )

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    import sys

    for title, host, port, extra in [
        ("H200 | 262144 token policy", sys.argv[1], sys.argv[2], "tail -2 policy.log"),
        (
            "RTX | frozen judge",
            sys.argv[3],
            sys.argv[4],
            "du -sh weights; tail -2 judge.log",
        ),
    ]:
        script = (
            "cd /workspace/enron; date -u; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv; "
            + extra
        )
        threading.Thread(
            target=poll, args=(title, host, port, script), daemon=True
        ).start()
    ThreadingHTTPServer(("127.0.0.1", 18771), Handler).serve_forever()
