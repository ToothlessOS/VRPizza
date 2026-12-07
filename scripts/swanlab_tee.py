#!/usr/bin/env python
"""Run a command, tee its output to a text file, and mirror that file to SwanLab.

The evaluation drivers (``notebooks/eval_pomo.py`` and ``notebooks/eval_rrc.py``) are
deliberately logger-free argparse harnesses: they print tables and save ``.npz``. This
wrapper adds the missing piece without touching them. It runs the driver as a child
process, copies every line of its combined stdout/stderr to the terminal and to a txt
file, and keeps that txt file attached to a SwanLab run.

SwanLab mirroring happens three ways:

* ``run.save(..., policy="live")`` at start (a watcher on the run's file mirror);
* ``run.save(..., policy="now")`` every ``--save-interval`` seconds, because the live
  watcher in SwanLab 0.10.4 observes the symlink under ``swanlog/<run>/files/``, not the
  real file under ``results/``, so it is not reliable on its own;
* a final ``run.log_text`` with the captured console, plus one last ``save(now)`` before
  ``run.finish`` (finish stops the watcher and cancels pending debounce timers).

SwanLab failures are warnings, never errors: a logging outage must not lose an evaluation.

Usage::

    .venv/bin/python scripts/swanlab_tee.py \\
        --project cvrp-lehd-sync --name my-eval \\
        --log-file results/my-eval.txt -- \\
        .venv/bin/python notebooks/eval_pomo.py --limit 8
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PROJECT = "cvrp-lehd-sync"
DEFAULT_KEY = "eval/console"
DEFAULT_SAVE_INTERVAL = 600.0
DEFAULT_TEXT_MAX_CHARS = 200_000
CHILD_GRACE_SECONDS = 60.0


def _split_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split at the first literal ``--`` into wrapper options and the child command."""
    if "--" not in argv:
        raise SystemExit("swanlab_tee.py: a literal `--` before the command is required")
    index = argv.index("--")
    return argv[:index], argv[index + 1 :]


def _parse_key_values(items: list[str] | None) -> dict[str, str]:
    """Turn repeated ``KEY=VALUE`` flags into a dict for the SwanLab config."""
    config: dict[str, str] = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"swanlab_tee.py: --config expects KEY=VALUE, got {item!r}")
        config[key] = value
    return config


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _warn(message: str) -> None:
    print(f"[swanlab_tee] warning: {message}", file=sys.stderr, flush=True)


def _init_swanlab(args: argparse.Namespace, config: dict[str, str]):
    """Create the SwanLab run, or return None if SwanLab is unavailable."""
    try:
        import swanlab
    except Exception as exc:  # noqa: BLE001 - logging must never break the evaluation
        _warn(f"could not import swanlab ({exc}); continuing without logging")
        return None

    kwargs = {
        "project": args.project,
        "name": args.name,
        "config": config,
        "on_online_error": "offline",
    }
    if args.group:
        kwargs["group"] = args.group
    if args.tag:
        kwargs["tags"] = args.tag
    if args.mode:
        kwargs["mode"] = args.mode
    try:
        return swanlab.init(**kwargs)
    except Exception as exc:  # noqa: BLE001
        _warn(f"swanlab.init failed ({exc}); continuing without logging")
        return None


def _save(run, path: Path, policy: str) -> None:
    """``run.save`` with the file's own directory as the base, guarded."""
    if run is None:
        return
    try:
        run.save(str(path), base_path=str(path.parent), policy=policy)
    except Exception as exc:  # noqa: BLE001
        _warn(f"swanlab save({policy}) failed: {exc}")


def _log_text(run, key: str, path: Path, caption: str, limit: int) -> None:
    if run is None:
        return
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001
        _warn(f"could not read {path} for log_text: {exc}")
        return
    if limit > 0 and len(text) > limit:
        text = text[-limit:]
        text = "... (truncated to the last {} characters)\n".format(limit) + text
    try:
        run.log_text(key=key, data=text, caption=caption)
    except Exception as exc:  # noqa: BLE001
        _warn(f"swanlab log_text failed: {exc}")


def _finish(run, state: str, error: str | None) -> None:
    if run is None:
        return
    try:
        run.finish(state=state, error=error)
    except Exception as exc:  # noqa: BLE001
        _warn(f"swanlab finish failed: {exc}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tee a command's output to a txt file and mirror it to SwanLab.",
        usage="%(prog)s [options] -- COMMAND [ARG ...]",
    )
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--name", required=True, help="SwanLab run (experiment) name")
    parser.add_argument("--log-file", required=True, help="txt result/log path")
    parser.add_argument(
        "--append",
        action="store_true",
        help="append to --log-file instead of truncating it",
    )
    parser.add_argument("--group", default=None)
    parser.add_argument("--tag", action="append", default=None)
    parser.add_argument(
        "--config",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="entry for the SwanLab run config; repeatable",
    )
    parser.add_argument(
        "--save-interval",
        type=float,
        default=DEFAULT_SAVE_INTERVAL,
        help="seconds between uploads of the log file (0 disables periodic uploads)",
    )
    parser.add_argument("--key", default=DEFAULT_KEY, help="SwanLab text key")
    parser.add_argument("--log-text-max-chars", type=int, default=DEFAULT_TEXT_MAX_CHARS)
    parser.add_argument(
        "--mode",
        choices=("online", "offline", "local", "disabled"),
        default=None,
        help="SwanLab mode; the default is SwanLab's own (SWANLAB_MODE or online)",
    )
    parser.add_argument(
        "--no-swanlab",
        action="store_true",
        help="tee only; do not create a SwanLab run",
    )
    return parser


def _write(fh, text: str) -> None:
    fh.write(text)
    fh.flush()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    options, command = _split_argv(argv)
    if not command:
        raise SystemExit("swanlab_tee.py: no command given after `--`")
    args = _build_parser().parse_args(options)

    log_path = Path(args.log_file)
    if not log_path.is_absolute():
        log_path = REPO_ROOT / log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)

    config = _parse_key_values(args.config)
    config.setdefault("command", shlex.join(command))
    config.setdefault("cwd", str(REPO_ROOT))
    job_id = os.environ.get("SLURM_JOB_ID", "n/a")
    config.setdefault("slurm_job_id", job_id)

    state: dict[str, object] = {"sig": None, "proc": None}
    run = None
    proc = None
    exit_code = 1

    fh = open(
        log_path,
        "a" if args.append else "w",
        encoding="utf-8",
        errors="replace",
        buffering=1,
    )
    try:
        _write(
            fh,
            f"# swanlab_tee: {args.name}\n"
            f"# command: {shlex.join(command)}\n"
            f"# cwd: {REPO_ROOT}\n"
            f"# host: {socket.gethostname()}  slurm_job_id: {job_id}\n"
            f"# started: {_timestamp()}\n\n",
        )

        if not args.no_swanlab:
            run = _init_swanlab(args, config)
            if run is not None:
                _save(run, log_path, "live")

        def _forward(signum, _frame):
            state["sig"] = signum
            _write(fh, f"\n# swanlab_tee: caught signal {signum}\n")
            child = state["proc"]
            if child is not None and child.poll() is None:
                try:
                    child.send_signal(signum)
                except Exception:  # noqa: BLE001
                    pass
            raise SystemExit(128 + signum)

        # Installed after swanlab.init, which installs its own SIGINT handler.
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, _forward)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("PYTHONIOENCODING", "utf-8")

        proc = subprocess.Popen(
            command,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        state["proc"] = proc
        last_save = time.monotonic()

        while True:
            line = proc.stdout.readline()
            if not line:
                break
            sys.stdout.write(line)
            sys.stdout.flush()
            _write(fh, line)
            if (
                run is not None
                and args.save_interval > 0
                and time.monotonic() - last_save >= args.save_interval
            ):
                _save(run, log_path, "now")
                last_save = time.monotonic()

        exit_code = proc.wait()
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.wait(timeout=CHILD_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGHUP, signal.SIG_DFL)

        sig = state["sig"]
        if sig is not None:
            exit_code = 128 + int(sig)
        elif proc is not None and proc.returncode is not None:
            exit_code = proc.returncode

        _write(
            fh,
            f"\n# finished: {_timestamp()}\n"
            f"# exit code: {exit_code}\n"
            f"# signal: {sig if sig is not None else 'none'}\n",
        )
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass
        fh.close()

        if run is not None:
            _save(run, log_path, "now")
            _log_text(run, args.key, log_path, args.name, args.log_text_max_chars)
            if sig is not None:
                _finish(run, "aborted", f"terminated by signal {sig}")
            elif exit_code == 0:
                _finish(run, "success", None)
            else:
                _finish(run, "crashed", f"command exited with code {exit_code}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
