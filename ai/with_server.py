"""Runs one command with the inference server up: starts infer_server.py, replaces the token
{port} in the command with its port, waits for the command, stops the server. Exit code = the
command's. Usage: python with_server.py -- engine-rs/target/release/arena.exe ... --gpu {port}"""

import subprocess
import sys
from pathlib import Path

AI = Path(__file__).resolve().parent

if __name__ == "__main__":
    # --full-speed (before the "--"): server and command run without Windows power throttling (full_speed.py)
    mine = sys.argv[1 : sys.argv.index("--")] if "--" in sys.argv else []
    cmd = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    fast = "--full-speed" in mine
    server = subprocess.Popen([sys.executable, str(AI / "infer_server.py"), *(["--full-speed"] if fast else [])],
                              cwd=AI, stdout=subprocess.PIPE, text=True)
    try:
        ready = server.stdout.readline().split()
        if not ready or ready[0] != "ready":
            raise SystemExit("inference server did not start")
        cmd = [c.replace("{port}", ready[1]) for c in cmd]
        proc = subprocess.Popen(cmd)
        if fast:
            import full_speed
            full_speed.set_full_speed(proc.pid)
        sys.exit(proc.wait())
    finally:
        server.kill()
