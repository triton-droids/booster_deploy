"""A record of every run on the robot: what ran, with which code, and what it printed.

deploy.py opens one for each run on the real robot. It makes a folder
<log dir>/<YYYYMMDD_HHMMSS>_<task>/ with

- run.json: task, command line, note, host, the deployed version (the VERSION
  file next to booster_deploy), start, and at the end: end, duration and how
  the run ended ("ok", "keyboard interrupt", "safety stop: fell", "safety stop:
  <reason>", "exit <code>" or the exception).
  A run that was killed or lost power keeps "end": null.
- console.log: everything the run printed, the policy process included
  (stdout and stderr go through `tee`, so the terminal shows it as before).

The log dir is $K1_RUN_LOG_DIR, else ~/triton/logs/runs. Logging never stops
a run: if it cannot start, deploy.py says so and runs without it.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


def log_root() -> Path:
    return Path(os.environ.get("K1_RUN_LOG_DIR") or Path.home() / "triton" / "logs" / "runs")


def deployed_version(deploy_dir: Path) -> str | None:
    """The VERSION file written next to booster_deploy at each sync, or the git commit."""
    version = deploy_dir.parent / "VERSION"
    if version.is_file():
        return version.read_text().strip()
    try:
        out = subprocess.run(["git", "-C", str(deploy_dir), "describe", "--always", "--dirty"],
                             capture_output=True, text=True, timeout=5)
        return f"git {out.stdout.strip()}" if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


class RunLog:
    def __init__(self, task: str, argv: list[str], note: str | None = None,
                 root: Path | None = None, deploy_dir: Path | None = None) -> None:
        self.started = time.time()
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(self.started))
        self.dir = Path(root or log_root()) / f"{stamp}_{task}"
        self.dir.mkdir(parents=True, exist_ok=False)
        self.meta = {
            "task": task,
            "argv": argv,
            "note": note,
            "host": socket.gethostname(),
            "version": deployed_version(Path(deploy_dir or Path.cwd()).resolve()),
            "start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started)),
            "start_unix": self.started,
            "start_monotonic": time.monotonic(),  # the robot's wall clock is not synchronised
            "end": None,
            "duration_s": None,
            "ended": None,
        }
        self._write()
        self._tee: subprocess.Popen | None = None
        self._saved: tuple[int, int] | None = None
        self._start_tee()

    def _write(self) -> None:
        tmp = self.dir / "run.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=2) + "\n")
        tmp.replace(self.dir / "run.json")

    def _start_tee(self) -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        # Its own session and -i: Ctrl-C must not end tee before the run's last lines.
        self._tee = subprocess.Popen(["tee", "-i", "-a", str(self.dir / "console.log")],
                                     stdin=subprocess.PIPE, start_new_session=True)
        self._saved = (os.dup(1), os.dup(2))
        os.dup2(self._tee.stdin.fileno(), 1)
        os.dup2(self._tee.stdin.fileno(), 2)
        # Through a pipe Python would hold lines back: the prompts must show at once,
        # also from processes started later.
        os.environ["PYTHONUNBUFFERED"] = "1"
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(line_buffering=True)
            except (AttributeError, ValueError):
                pass

    def finish(self, ended: str) -> None:
        """Call once, when the run is over. ended: "ok", "keyboard interrupt", ..."""
        now = time.time()
        if ended == "safety stop":
            ended = self._safety_stop_reason()
        self.meta.update(end=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
                         duration_s=round(now - self.started, 1), ended=ended)
        print(f"[run log] {ended}; {self.dir}", flush=True)
        try:
            self._write()
        finally:
            self._stop_tee()

    def _safety_stop_reason(self) -> str:
        """ "safety stop: <why>", the why from the run's own lines ("fell" for the tilt check)."""
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            lines = (self.dir / "console.log").read_text(errors="replace").splitlines()
        except OSError:
            return "safety stop"
        if any("Falling detected" in line for line in lines):
            return "safety stop: fell"
        reasons = [line.split("Safety stop:", 1)[1].strip() for line in lines if "Safety stop:" in line]
        return f"safety stop: {reasons[-1]}" if reasons else "safety stop"

    def _stop_tee(self) -> None:
        if self._saved is None:
            return
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self._saved[0], 1)
        os.dup2(self._saved[1], 2)
        os.close(self._saved[0])
        os.close(self._saved[1])
        self._saved = None
        self._tee.stdin.close()
        try:
            self._tee.wait(timeout=3)
        except subprocess.TimeoutExpired:  # a process of the run still holds the pipe
            pass


def start(task: str, argv: list[str], note: str | None = None) -> RunLog | None:
    """A RunLog, or None (with a line saying why) if it cannot be made."""
    try:
        log = RunLog(task, argv, note)
    except Exception as e:  # noqa: BLE001  logging must never stop a run
        print(f"[run log] NOT LOGGING this run: {type(e).__name__}: {e}", flush=True)
        return None
    print(f"[run log] {log.dir}", flush=True)
    return log
