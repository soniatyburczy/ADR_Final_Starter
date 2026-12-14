"""See your score on every automatically graded part except the hidden test score.

    python check_submission.py            # everything except the GUI
    python check_submission.py --gui      # also starts your server and runs the contract tests

The grader imports these same checks. It adds the hidden test score (45 points) and re-runs your rules system and
GUI in a sandbox with no internet access (see the assignment).
"""
import argparse
import os
import socket
import subprocess
import sys
import time

import requests

from adrkit import checks as C


def start_server(port):
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.server:app", "--port", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env={**os.environ})
    for _ in range(240):
        try:
            requests.get(f"http://127.0.0.1:{port}/api/systems", timeout=2)
            return proc
        except requests.RequestException:
            time.sleep(1)
    return proc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true")
    a = ap.parse_args()
    parts = [("A format", C.check_format), ("C dev numbers", C.check_dev_numbers), ("D experiments", C.check_experiments),
             ("E error analysis", C.check_errors), ("H report", C.check_report)]
    total = got = 0
    for name, fn in parts:
        pts, mx, notes = fn("submission")
        got, total = got + pts, total + mx
        print(f"{name:18s} {pts:5.1f} / {mx}")
        for n in notes:
            print("    -", n)
    if a.gui:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        proc = start_server(port)
        try:
            pts, mx, notes = C.check_gui(f"http://127.0.0.1:{port}")
        finally:
            proc.terminate()
        got, total = got + pts, total + mx
        print(f"{'G GUI':18s} {pts:5.1f} / {mx}")
        for n in notes:
            print("    -", n)
    print(f"{'checked here':18s} {got:5.1f} / {total}")
    print("Graded only by the grader: B hidden test score (45), F sandboxed re-run of your rules system (10)"
          + ("" if a.gui else ", G GUI (10; check it with --gui)"))


if __name__ == "__main__":
    main()
