#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import signal
import sys
import time
from dataclasses import dataclass
from typing import Iterable, Optional


@dataclass(frozen=True)
class MemInfo:
    total_kb: int
    available_kb: int
    swap_total_kb: int
    swap_free_kb: int


@dataclass(frozen=True)
class ProcInfo:
    pid: int
    rss_kb: int
    comm: str
    cmdline: str


def _read_meminfo() -> MemInfo:
    wanted = {
        "MemTotal": None,
        "MemAvailable": None,
        "SwapTotal": 0,
        "SwapFree": 0,
    }
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            key = parts[0].rstrip(":")
            if key in wanted:
                # /proc/meminfo uses kB
                wanted[key] = int(parts[1])

    if wanted["MemTotal"] is None or wanted["MemAvailable"] is None:
        raise RuntimeError("failed to parse /proc/meminfo")

    return MemInfo(
        total_kb=int(wanted["MemTotal"]),
        available_kb=int(wanted["MemAvailable"]),
        swap_total_kb=int(wanted["SwapTotal"] or 0),
        swap_free_kb=int(wanted["SwapFree"] or 0),
    )


def _read_text(path: str, max_bytes: int = 4096) -> str:
    try:
        with open(path, "rb") as f:
            data = f.read(max_bytes)
        return data.decode("utf-8", errors="replace")
    except Exception:
        return ""


_VMRSS_RE = re.compile(r"^VmRSS:\s+(\d+)\s+kB\s*$", re.MULTILINE)
_NAME_RE = re.compile(r"^Name:\s+(.+?)\s*$", re.MULTILINE)


def _iter_processes() -> Iterable[ProcInfo]:
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)

        status_text = _read_text(f"/proc/{pid}/status")
        if not status_text:
            continue

        m_rss = _VMRSS_RE.search(status_text)
        if not m_rss:
            rss_kb = 0
        else:
            try:
                rss_kb = int(m_rss.group(1))
            except Exception:
                rss_kb = 0

        m_name = _NAME_RE.search(status_text)
        comm = m_name.group(1).strip() if m_name else ""

        cmd_raw = b""
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd_raw = f.read(8192)
        except Exception:
            cmd_raw = b""

        if cmd_raw:
            cmdline = cmd_raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        else:
            cmdline = ""

        yield ProcInfo(pid=pid, rss_kb=rss_kb, comm=comm, cmdline=cmdline)


def _format_gb(kb: int) -> str:
    return f"{kb / (1024.0 * 1024.0):.2f}GB"


def _pick_top(procs: Iterable[ProcInfo], *, exclude_pids: set[int], exclude_regex: Optional[re.Pattern[str]]) -> list[ProcInfo]:
    filtered: list[ProcInfo] = []
    for p in procs:
        if p.pid in exclude_pids:
            continue
        ident = p.cmdline or p.comm
        if exclude_regex is not None and exclude_regex.search(ident):
            continue
        filtered.append(p)

    filtered.sort(key=lambda x: x.rss_kb, reverse=True)
    return filtered


def _kill_process(pid: int, *, grace_s: float, log) -> bool:
    try:
        os.kill(pid, signal.SIGTERM)
        log(f"kill: sent SIGTERM to pid={pid}")
    except ProcessLookupError:
        log(f"kill: pid={pid} already gone")
        return True
    except PermissionError as e:
        log(f"kill: SIGTERM pid={pid} permission denied: {e}")
        return False
    except Exception as e:
        log(f"kill: SIGTERM pid={pid} failed: {e}")
        return False

    deadline = time.time() + grace_s
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            log(f"kill: pid={pid} exited after SIGTERM")
            return True
        except Exception:
            break
        time.sleep(0.1)

    try:
        os.kill(pid, signal.SIGKILL)
        log(f"kill: sent SIGKILL to pid={pid}")
    except ProcessLookupError:
        log(f"kill: pid={pid} already gone before SIGKILL")
        return True
    except PermissionError as e:
        log(f"kill: SIGKILL pid={pid} permission denied: {e}")
        return False
    except Exception as e:
        log(f"kill: SIGKILL pid={pid} failed: {e}")
        return False

    return True


def _now_ts() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Monitor system memory and kill the top RSS process when crossing a threshold.")
    parser.add_argument("--interval", type=float, default=1.0, help="poll interval seconds")
    parser.add_argument("--min-available-gb", type=float, default=2.0, help="trigger if MemAvailable < this value (GB)")
    parser.add_argument("--min-available-ratio", type=float, default=0.10, help="trigger if MemAvailable/MemTotal < this ratio")
    parser.add_argument("--topn", type=int, default=5, help="log top N RSS processes")
    parser.add_argument("--kill-grace-s", type=float, default=2.0, help="seconds to wait after SIGTERM before SIGKILL")
    parser.add_argument("--no-kill", action="store_true", help="do not kill, only log")
    parser.add_argument("--exclude-regex", type=str, default=r"(^|/)(memory_guard\.py)(\s|$)", help="regex to exclude processes by cmdline/comm")
    parser.add_argument("--log-file", type=str, default="", help="log file path; default: ../logs/memory_guard_<ts>.log")

    args = parser.parse_args(argv)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_log_dir = os.path.abspath(os.path.join(script_dir, "..", "logs"))
    os.makedirs(default_log_dir, exist_ok=True)

    if args.log_file:
        log_path = os.path.abspath(args.log_file)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
    else:
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(default_log_dir, f"memory_guard_{ts}.log")

    exclude_regex = re.compile(args.exclude_regex) if args.exclude_regex else None
    exclude_pids = {os.getpid(), 1}

    def _write_file(out: str) -> None:
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(out + "\n")
        except Exception:
            pass

    def log(line: str, *, to_console: bool = True, to_file: bool = True) -> None:
        out = f"[{_now_ts()}] {line}"
        if to_console:
            print(out, flush=True)
        if to_file:
            _write_file(out)

    log(f"start: pid={os.getpid()} interval={args.interval}s min_avail_gb={args.min_available_gb} min_avail_ratio={args.min_available_ratio} no_kill={args.no_kill}")
    log(f"log_file: {log_path}")

    min_avail_kb = int(args.min_available_gb * 1024.0 * 1024.0)

    while True:
        try:
            mem = _read_meminfo()
            avail_ratio = mem.available_kb / mem.total_kb if mem.total_kb > 0 else 0.0

            procs_sorted = _pick_top(_iter_processes(), exclude_pids=exclude_pids, exclude_regex=exclude_regex)
            top = procs_sorted[: max(args.topn, 1)]

            top1 = top[0] if top else None
            top1_desc = (
                f"pid={top1.pid} rss={_format_gb(top1.rss_kb)} cmd={top1.cmdline or top1.comm}" if top1 else "<none>"
            )

            # Console: keep one concise summary line per interval.
            # File: keep the same summary plus detailed top-N lines.
            summary = (
                "mem: "
                f"avail={_format_gb(mem.available_kb)}/{_format_gb(mem.total_kb)} "
                f"ratio={avail_ratio:.3f} "
                f"swap_free={_format_gb(mem.swap_free_kb)}/{_format_gb(mem.swap_total_kb)} "
                f"top1={top1_desc}"
            )
            log(summary, to_console=True, to_file=True)

            for i, p in enumerate(top, start=1):
                ident = p.cmdline or p.comm
                log(f"top{i}: pid={p.pid} rss={_format_gb(p.rss_kb)} {ident}", to_console=False, to_file=True)

            triggered = (mem.available_kb < min_avail_kb) or (avail_ratio < args.min_available_ratio)
            if triggered and top1 is not None:
                log(
                    "trigger: "
                    f"MemAvailable={_format_gb(mem.available_kb)} (min {args.min_available_gb:.2f}GB) "
                    f"ratio={avail_ratio:.3f} (min {args.min_available_ratio}) "
                    f"target_pid={top1.pid}"
                )
                if args.no_kill:
                    log("action: no-kill enabled; skipping kill")
                else:
                    ok = _kill_process(top1.pid, grace_s=args.kill_grace_s, log=log)
                    log(f"action: kill_done ok={ok} target_pid={top1.pid}")

        except KeyboardInterrupt:
            log("stop: KeyboardInterrupt")
            return 0
        except Exception as e:
            log(f"error: {e!r}")

        time.sleep(max(args.interval, 0.1))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
