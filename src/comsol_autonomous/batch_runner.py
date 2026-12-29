"""Async COMSOL compile/batch subprocess manager and pure-Python CSV validity gates."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import os
import signal
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .discovery import find_comsol_bin
from .protocol import (
    ComsolMCPError,
    E_BACKEND_UNAVAILABLE,
    E_COMPILE_FAILED,
    E_INVALID_ARGUMENT,
    E_JOB_NOT_FOUND,
    resolve_safe_path,
)

logger = logging.getLogger("comsol_autonomous.batch")


def _pid_alive(pid: int | None) -> bool:
    if not pid or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _tail_text(path: Path, max_lines: int = 40) -> str:
    if not path.exists():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max(1, int(max_lines)):])
    except Exception as exc:
        return f"<error reading {path}: {exc}>"


@dataclass
class _TrackedJob:
    job_id: str
    job_name: str
    command: list[str]
    cwd: str
    input_file: str
    output_file: str | None
    log_path: Path
    stdout_path: Path
    stderr_path: Path
    meta_path: Path
    start_time: float
    process: asyncio.subprocess.Process | None = None
    pid: int | None = None
    status: str = "running"
    returncode: int | None = None
    end_time: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        wall = (self.end_time or time.time()) - self.start_time
        return {
            "job_id": self.job_id,
            "job_name": self.job_name,
            "pid": self.pid,
            "status": self.status,
            "returncode": self.returncode,
            "started_at": self.start_time,
            "ended_at": self.end_time,
            "wall_seconds": round(wall, 2),
            "command": self.command,
            "cwd": self.cwd,
            "input_file": self.input_file,
            "output_file": self.output_file,
            "log_path": str(self.log_path),
            "stdout_path": str(self.stdout_path),
            "stderr_path": str(self.stderr_path),
            "meta_path": str(self.meta_path),
        }

    def persist(self) -> None:
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any], meta_path: Path) -> "_TrackedJob":
        job_id = str(data["job_id"])
        log_path = Path(str(data.get("log_path") or meta_path.parent / "batch.log"))
        stdout_path = Path(str(data.get("stdout_path") or meta_path.parent / "stdout.log"))
        stderr_path = Path(str(data.get("stderr_path") or meta_path.parent / "stderr.log"))
        started_at = data.get("started_at")
        ended_at = data.get("ended_at")
        try:
            start_val = float(started_at) if started_at is not None else None
        except (TypeError, ValueError):
            start_val = None
        if start_val is None:
            wall = data.get("wall_seconds")
            try:
                if ended_at is not None and wall is not None:
                    start_val = float(ended_at) - float(wall)
                else:
                    raise ValueError("missing timestamps")
            except (TypeError, ValueError):
                start_val = meta_path.stat().st_mtime
        try:
            end_val = float(ended_at) if ended_at is not None else None
        except (TypeError, ValueError):
            end_val = None
        status = str(data.get("status") or "unknown")
        rc = data.get("returncode")
        pid_val = data.get("pid")
        pid = int(pid_val) if isinstance(pid_val, (int, float)) and not isinstance(pid_val, bool) else None
        return cls(
            job_id=job_id,
            job_name=str(data.get("job_name") or job_id),
            command=[str(x) for x in (data.get("command") or [])],
            cwd=str(data.get("cwd") or ""),
            input_file=str(data.get("input_file") or ""),
            output_file=(str(data["output_file"]) if data.get("output_file") else None),
            log_path=log_path,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            meta_path=meta_path,
            start_time=start_val,
            pid=pid,
            status=status,
            returncode=int(rc) if isinstance(rc, (int, float)) and not isinstance(rc, bool) else None,
            end_time=end_val,
        )


class BatchJobManager:
    """Manages non-blocking COMSOL Java compilation and headless batch solver jobs."""

    def __init__(self, comsol_bin: Path | None = None, jobs_dir: Path | None = None) -> None:
        self._comsol_bin = comsol_bin or find_comsol_bin()
        default_dir = Path.home() / ".cache" / "comsol-autonomous" / "jobs"
        self._jobs_dir = (jobs_dir or default_dir).expanduser().resolve()
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, _TrackedJob] = {}
        self._stdout_handles: dict[str, Any] = {}
        self._stderr_handles: dict[str, Any] = {}
        self._load_existing_jobs()

    def _load_existing_jobs(self) -> None:
        for meta_path in sorted(self._jobs_dir.glob("*/job.json")):
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict) or not raw.get("job_id"):
                    raise ValueError("missing job_id")
                job = _TrackedJob.from_dict(raw, meta_path)
            except Exception as exc:
                logger.warning("Skipping unreadable job metadata %s: %s", meta_path, exc)
                continue
            self._jobs[job.job_id] = job

    def _require_bin(self) -> Path:
        if not self._comsol_bin or not self._comsol_bin.exists():
            raise ComsolMCPError(
                E_BACKEND_UNAVAILABLE,
                "COMSOL CLI binary was not found on this machine.",
                hint="Set COMSOL_BIN or install COMSOL Multiphysics.",
            )
        return self._comsol_bin

    def _refresh_job(self, job: _TrackedJob) -> None:
        if job.status != "running":
            return
        if job.process is not None:
            rc = job.process.returncode
            if rc is not None:
                job.returncode = int(rc)
                job.end_time = time.time()
                job.status = "completed" if rc == 0 else "failed"
                self._close_handles(job.job_id)
                job.persist()
            return
        if not _pid_alive(job.pid):
            job.end_time = job.end_time or time.time()
            job.status = "unknown"
            job.persist()

    def _close_handles(self, job_id: str) -> None:
        for store in (self._stdout_handles, self._stderr_handles):
            fh = store.pop(job_id, None)
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass

    def _get_job(self, job_id: str) -> _TrackedJob:
        job = self._jobs.get(job_id)
        if job is None:
            raise ComsolMCPError(
                E_JOB_NOT_FOUND,
                f"Batch job '{job_id}' not found.",
                hint="Call comsol_batch_list to view tracked jobs.",
            )
        self._refresh_job(job)
        return job

    async def compile_java(
        self,
        java_file: str,
        classpath_add: str | None = None,
        cwd: str | None = None,
        timeout: int = 180,
    ) -> dict[str, Any]:
        """Compile a COMSOL Model Java file using ``comsol compile``."""
        comsol_bin = self._require_bin()
        src_path = resolve_safe_path(java_file, must_exist=True)
        run_cwd = resolve_safe_path(cwd, must_exist=True) if cwd else src_path.parent
        cmd = [str(comsol_bin), "compile"]
        if classpath_add:
            cmd.extend(["-classpathadd", classpath_add])
        cmd.append(str(src_path))

        t0 = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(run_cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=max(10, int(timeout)))
        except asyncio.TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise ComsolMCPError(
                E_COMPILE_FAILED,
                f"comsol compile timed out after {timeout}s.",
                details={"command": cmd},
            ) from exc

        wall = time.monotonic() - t0
        stdout = out_b.decode("utf-8", errors="replace")
        stderr = err_b.decode("utf-8", errors="replace")
        class_file = src_path.with_suffix(".class")
        rc = int(proc.returncode or 0)
        return {
            "returncode": rc,
            "compiled": rc == 0 and class_file.exists(),
            "java_file": str(src_path),
            "class_file": str(class_file) if class_file.exists() else None,
            "class_bytes": class_file.stat().st_size if class_file.exists() else 0,
            "command": cmd,
            "wall_seconds": round(wall, 2),
            "stdout": stdout[-4000:],
            "stderr": stderr[-4000:],
        }

    async def start_batch(
        self,
        input_file: str,
        output_file: str | None = None,
        cores: int = 4,
        renderer: str = "sw",
        nosave: bool = False,
        study: str | None = None,
        pname: str | None = None,
        plist: str | None = None,
        extra_args: list[str] | None = None,
        cwd: str | None = None,
        job_name: str | None = None,
    ) -> dict[str, Any]:
        """Start a non-blocking ``comsol batch`` subprocess and persist metadata."""
        comsol_bin = self._require_bin()
        inp = resolve_safe_path(input_file, must_exist=True)
        run_cwd = resolve_safe_path(cwd, must_exist=True) if cwd else inp.parent

        job_id = uuid.uuid4().hex[:10]
        jdir = self._jobs_dir / job_id
        jdir.mkdir(parents=True, exist_ok=True)
        log_path = jdir / "batch.log"
        stdout_path = jdir / "stdout.log"
        stderr_path = jdir / "stderr.log"
        meta_path = jdir / "job.json"

        cmd = [
            str(comsol_bin),
            "-np",
            str(max(1, int(cores))),
            "-3drend",
            renderer,
            "batch",
            "-inputfile",
            str(inp),
            "-batchlog",
            str(log_path),
        ]
        resolved_out: str | None = None
        if output_file:
            out_p = resolve_safe_path(output_file)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["-outputfile", str(out_p)])
            resolved_out = str(out_p)
        if nosave:
            cmd.append("-nosave")
        if study:
            cmd.extend(["-study", study])
        if pname:
            cmd.extend(["-pname", pname])
        if plist:
            cmd.extend(["-plist", plist])
        if extra_args:
            cmd.extend([str(x) for x in extra_args])

        out_fh = stdout_path.open("w", encoding="utf-8")
        err_fh = stderr_path.open("w", encoding="utf-8")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(run_cwd),
            stdout=out_fh,
            stderr=err_fh,
        )
        self._stdout_handles[job_id] = out_fh
        self._stderr_handles[job_id] = err_fh

        job = _TrackedJob(
            job_id=job_id,
            job_name=job_name or inp.stem,
            command=cmd,
            cwd=str(run_cwd),
            input_file=str(inp),
            output_file=resolved_out,
            log_path=log_path,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            meta_path=meta_path,
            start_time=time.time(),
            process=proc,
            pid=proc.pid,
            status="running",
        )
        job.persist()
        self._jobs[job_id] = job
        return job.to_dict()

    async def get_status(self, job_id: str, tail_lines: int = 30) -> dict[str, Any]:
        job = self._get_job(job_id)
        data = job.to_dict()
        data["batch_log_tail"] = _tail_text(job.log_path, tail_lines)
        data["stderr_tail"] = _tail_text(job.stderr_path, min(tail_lines, 20))
        return data

    async def read_log(self, job_id: str, tail_lines: int = 100) -> dict[str, Any]:
        job = self._get_job(job_id)
        return {
            "job_id": job.job_id,
            "status": job.status,
            "batch_log": _tail_text(job.log_path, tail_lines),
            "stdout": _tail_text(job.stdout_path, tail_lines),
            "stderr": _tail_text(job.stderr_path, tail_lines),
        }

    async def cancel_job(self, job_id: str) -> dict[str, Any]:
        job = self._get_job(job_id)
        if job.status != "running":
            return {"job_id": job.job_id, "cancelled": False, "status": job.status}
        if job.process is None:
            return await self._cancel_recovered_job(job)
        try:
            job.process.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(job.process.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            try:
                job.process.kill()
            except ProcessLookupError:
                pass
            await job.process.wait()
        job.returncode = job.process.returncode
        job.end_time = time.time()
        job.status = "cancelled"
        self._close_handles(job.job_id)
        job.persist()
        return {"job_id": job.job_id, "cancelled": True, "status": job.status, "returncode": job.returncode}

    async def _cancel_recovered_job(self, job: _TrackedJob) -> dict[str, Any]:
        if not _pid_alive(job.pid):
            job.end_time = job.end_time or time.time()
            job.status = "unknown"
            job.persist()
            return {"job_id": job.job_id, "cancelled": False, "status": job.status}
        try:
            os.kill(int(job.pid), signal.SIGTERM)
        except ProcessLookupError:
            job.end_time = time.time()
            job.status = "unknown"
            job.persist()
            return {"job_id": job.job_id, "cancelled": False, "status": job.status}
        except PermissionError as exc:
            raise ComsolMCPError(
                E_INVALID_ARGUMENT,
                f"Permission denied terminating recovered job '{job.job_id}' (pid {job.pid}).",
            ) from exc
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if not _pid_alive(job.pid):
                break
            await asyncio.sleep(0.1)
        if _pid_alive(job.pid):
            try:
                os.kill(int(job.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        job.end_time = time.time()
        job.status = "cancelled"
        job.persist()
        return {"job_id": job.job_id, "cancelled": True, "status": job.status, "returncode": job.returncode}

    async def list_jobs(self) -> dict[str, Any]:
        items = []
        for job in self._jobs.values():
            self._refresh_job(job)
            items.append(job.to_dict())
        return {"jobs_dir": str(self._jobs_dir), "count": len(items), "jobs": items}

    def close_all_handles(self) -> None:
        for job_id in list(self._stdout_handles.keys()):
            self._close_handles(job_id)


def check_csv_gate(csv_path: str, rules: dict[str, Any]) -> dict[str, Any]:
    """Evaluate physical and numerical validity gates on a CSV output file.

    Supported ``rules`` keys:
      - ``min_rows`` (int): minimum number of data rows required.
      - ``columns`` (dict[str, dict]): per-column checks supporting:
          - ``min_ge`` (float): column minimum must be >= threshold
          - ``max_le`` (float): column maximum must be <= threshold
          - ``abs_max_le`` (float): max(|col|) must be <= threshold
          - ``no_nan`` (bool): fail if any NaN/Inf values exist (default True)
    """
    path = resolve_safe_path(csv_path, must_exist=True)
    if not isinstance(rules, dict):
        raise ComsolMCPError(E_INVALID_ARGUMENT, "rules must be a dict.")

    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not fieldnames:
        raise ComsolMCPError(E_INVALID_ARGUMENT, f"CSV file has no header row: {path}")

    checks: list[dict[str, Any]] = []
    all_passed = True

    min_rows = rules.get("min_rows")
    if min_rows is not None:
        ok = len(rows) >= int(min_rows)
        if not ok:
            all_passed = False
        checks.append({"check": "min_rows", "observed": len(rows), "threshold": int(min_rows), "passed": ok})

    col_rules: dict[str, dict[str, Any]] = rules.get("columns", {})
    for col, spec in col_rules.items():
        if col not in fieldnames:
            all_passed = False
            checks.append({"column": col, "check": "column_exists", "passed": False, "available": fieldnames})
            continue
        raw_vals: list[float] = []
        parse_errors = 0
        for row in rows:
            txt = (row.get(col) or "").strip()
            try:
                raw_vals.append(float(txt))
            except ValueError:
                parse_errors += 1
        if parse_errors or not raw_vals:
            all_passed = False
            checks.append(
                {
                    "column": col,
                    "check": "numeric_parse",
                    "passed": False,
                    "parse_errors": parse_errors,
                    "count": len(raw_vals),
                }
            )
            continue

        arr = np.asarray(raw_vals, dtype=np.float64)
        finite_mask = np.isfinite(arr)
        has_nonfinite = not bool(np.all(finite_mask))

        if spec.get("no_nan", True):
            ok = not has_nonfinite
            if not ok:
                all_passed = False
            checks.append(
                {
                    "column": col,
                    "check": "no_nan",
                    "nonfinite_count": int(arr.size - int(np.count_nonzero(finite_mask))),
                    "passed": ok,
                }
            )

        finite_arr = arr[finite_mask]
        if finite_arr.size == 0:
            all_passed = False
            continue

        col_min = float(np.min(finite_arr))
        col_max = float(np.max(finite_arr))
        col_abs_max = float(np.max(np.abs(finite_arr)))

        if "min_ge" in spec:
            thr = float(spec["min_ge"])
            ok = col_min >= thr
            if not ok:
                all_passed = False
            checks.append({"column": col, "check": "min_ge", "observed": col_min, "threshold": thr, "passed": ok})
        if "max_le" in spec:
            thr = float(spec["max_le"])
            ok = col_max <= thr
            if not ok:
                all_passed = False
            checks.append({"column": col, "check": "max_le", "observed": col_max, "threshold": thr, "passed": ok})
        if "abs_max_le" in spec:
            thr = float(spec["abs_max_le"])
            ok = col_abs_max <= thr
            if not ok:
                all_passed = False
            checks.append({"column": col, "check": "abs_max_le", "observed": col_abs_max, "threshold": thr, "passed": ok})

    return {
        "csv_path": str(path),
        "rows": len(rows),
        "columns": fieldnames,
        "passed": all_passed,
        "checks": checks,
    }
