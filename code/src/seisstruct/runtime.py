"""Committed units, immutable run identity, and crash-safe local checkpoints."""
from __future__ import annotations
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import time
import uuid
from datetime import datetime, timezone
import numpy as np
import psutil
import torch


def utc():
    return datetime.now(timezone.utc).isoformat()


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_bytes(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temp.open("xb") as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def atomic_json(path, obj):
    atomic_bytes(path, json_bytes(obj))


def atomic_npz(path, **arrays):
    data = io.BytesIO(); np.savez_compressed(data, **arrays)
    atomic_bytes(path, data.getvalue())


def code_fingerprint(root):
    paths = sorted((Path(root) / "code" / "src").rglob("*.py"))
    return hashlib.sha256(json_bytes({str(p.relative_to(root)): sha256_file(p) for p in paths})).hexdigest()


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA checkpoint requires CUDA for exact resume")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def set_determinism(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def valid_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,180}", value):
        raise ValueError(f"Unsafe identifier: {value!r}")
    return value


@contextlib.contextmanager
def _initialization_lock(path):
    """OS-released byte lock serializes first manifest creation, even on a crash."""
    with Path(path).open('a+b') as stream:
        if stream.tell()==0: stream.write(b'0');stream.flush()
        stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_LOCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX)
        try:yield
        finally:
            stream.seek(0)
            if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


class RunStore:
    def __init__(self, root, run_id, config):
        self.root = Path(root).resolve()
        self.path = self.root / "runs" / valid_id(run_id)
        self.path.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.config_sha = hashlib.sha256(json_bytes(config)).hexdigest()
        self.code_sha = code_fingerprint(self.root)
        self.manifest_path = self.path / "run_manifest.json"
        for rel, expected in config.get("input_hashes", {}).items():
            p = (self.root / rel).resolve()
            if not p.is_relative_to(self.root) or sha256_file(p) != expected:
                raise ValueError(f"Input hash mismatch: {rel}")
        with _initialization_lock(self.path / '.init.lock'):
            if self.manifest_path.exists():
                manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if manifest["config_sha256"] != self.config_sha or manifest["code_sha256"] != self.code_sha:
                    raise ValueError("Run identity changed: use a new run_id for changed code/config/inputs")
            else:
                atomic_json(self.path / "config.json", config)
                atomic_json(self.manifest_path, {"run_id": run_id, "created_utc": utc(),
                    "config_sha256": self.config_sha, "code_sha256": self.code_sha,
                    "execution_status": "planned", "acceptance_status": "not_reviewed",
                    "purpose": config.get("purpose", "unspecified"), "attempts": []})
        for folder in ("units", "checkpoints", "metrics/events", "attempts", "analysis", "figures", "provenance"):
            (self.path / folder).mkdir(parents=True, exist_ok=True)

    def status(self, execution=None, acceptance=None, **extra):
        m = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if execution is not None: m["execution_status"] = execution
        if acceptance is not None: m["acceptance_status"] = acceptance
        m.update(extra); m["updated_utc"] = utc(); atomic_json(self.manifest_path, m)

    @contextlib.contextmanager
    def lock(self):
        p = self.path / "writer.lock.json"
        token = uuid.uuid4().hex
        for _ in range(2):
            try:
                fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                with os.fdopen(fd, "wb") as f:
                    f.write(json_bytes({"pid": os.getpid(), "process_start": psutil.Process().create_time(),
                                        "token": token, "utc": utc()})); f.flush(); os.fsync(f.fileno())
                break
            except FileExistsError:
                try:
                    old = json.loads(p.read_text(encoding="utf-8"))
                    active = psutil.pid_exists(old["pid"]) and abs(psutil.Process(old["pid"]).create_time()-old["process_start"]) < .01
                except (ValueError, KeyError, psutil.Error):
                    # An incomplete freshly-created lock must not be stolen.
                    if time.time() - p.stat().st_mtime < 60:
                        raise RuntimeError("Fresh/incomplete writer lock; inspect before retrying")
                    active = False
                if active: raise RuntimeError("Another writer is active for this run")
                os.replace(p, p.with_name("stale-lock-" + uuid.uuid4().hex + ".json"))
        else:
            raise RuntimeError("Could not acquire writer lock")
        attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + token[:8]
        try:
            atomic_json(self.path / "attempts" / (attempt + ".json"), {"attempt_id": attempt, "started_utc": utc(), "pid": os.getpid()})
            m = json.loads(self.manifest_path.read_text(encoding="utf-8")); m["attempts"].append(attempt)
            atomic_json(self.manifest_path, m)
            yield attempt
        finally:
            if p.exists():
                now = json.loads(p.read_text(encoding="utf-8"))
                if now.get("token") == token: p.unlink()

    def commit_unit(self, unit_id, artifacts, metadata):
        valid_id(unit_id); entries = []
        for artifact in artifacts:
            p = Path(artifact).resolve()
            if not p.is_relative_to(self.path) or not p.is_file():
                raise ValueError("Unit output must be an existing file inside its run")
            entries.append({"path": str(p.relative_to(self.path)), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
        record = {"unit_id": unit_id, "artifacts": entries, "metadata": metadata,
                  "config_sha256": self.config_sha, "code_sha256": self.code_sha}
        target = self.path / "units" / unit_id / "commit.json"
        if target.exists():
            if json.loads(target.read_text(encoding="utf-8")) != record:
                raise ValueError("Conflicting committed unit; use a new unit/run")
            return record
        atomic_json(target, record)
        return record

    def unit_complete(self, unit_id):
        p = self.path / "units" / valid_id(unit_id) / "commit.json"
        if not p.exists(): return False
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
            if r["config_sha256"] != self.config_sha or r["code_sha256"] != self.code_sha: return False
            return bool(r["artifacts"]) and all((self.path/a["path"]).is_file() and
                (self.path/a["path"]).stat().st_size == a["bytes"] and sha256_file(self.path/a["path"]) == a["sha256"] for a in r["artifacts"])
        except (OSError, ValueError, KeyError):
            return False

    def save_checkpoint(self, step, state):
        if int(state["step"]) != int(step): raise ValueError("Step/state mismatch")
        base = self.path / "checkpoints" / f"step_{step:08d}"
        if base.with_suffix(".json").exists():
            raise ValueError("Refusing to overwrite a committed checkpoint")
        buffer = io.BytesIO(); torch.save(state, buffer)
        atomic_bytes(base.with_suffix(".pt"), buffer.getvalue())
        atomic_json(base.with_suffix(".json"), {"step": step, "path": base.with_suffix(".pt").name,
            "sha256": sha256_file(base.with_suffix(".pt")), "bytes": base.with_suffix(".pt").stat().st_size,
            "config_sha256": self.config_sha, "code_sha256": self.code_sha, "saved_utc": utc()})

    def latest_checkpoint(self):
        skipped = []
        for p in sorted((self.path / "checkpoints").glob("step_*.json"), reverse=True):
            try:
                m = json.loads(p.read_text(encoding="utf-8")); data = p.parent / m["path"]
                if data.parent != p.parent or m["config_sha256"] != self.config_sha or m["code_sha256"] != self.code_sha:
                    raise ValueError("Checkpoint identity mismatch")
                if data.stat().st_size != m["bytes"] or sha256_file(data) != m["sha256"]:
                    raise ValueError("Checkpoint checksum mismatch")
                # Only self-produced, committed and hash-verified local states are deserialized.
                state = torch.load(data, map_location="cpu", weights_only=False)
                if state["step"] != m["step"]: raise ValueError("Checkpoint step mismatch")
                if skipped: atomic_json(self.path / "attempts" / ("checkpoint-fallback-"+uuid.uuid4().hex+".json"), skipped)
                return state, m
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError) as exc:
                skipped.append({"path": p.name, "reason": str(exc)})
        if skipped: raise RuntimeError("All committed checkpoints failed validation")
        return None, None

    def record_metric(self, key, values):
        name = hashlib.sha256(key.encode()).hexdigest() + ".json"
        p = self.path / "metrics/events" / name
        event = {"key": key, **values}
        if p.exists():
            if json.loads(p.read_text(encoding="utf-8")) != event:
                raise ValueError("Metric key already has a different value")
            return
        atomic_json(p, event)

    def metrics(self):
        return sorted([json.loads(p.read_text(encoding="utf-8")) for p in (self.path / "metrics/events").glob("*.json")], key=lambda x: (x.get("step", 0), x["key"]))

    def export_metrics(self):
        records = self.metrics()
        fields = sorted({k for r in records for k in r})
        buf = io.StringIO(newline=""); writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)
        atomic_bytes(self.path / "metrics/history.csv", buf.getvalue().encode("utf-8-sig"))

    def handoff(self, text):
        atomic_bytes(self.path / 'attempts' / ('handoff-'+uuid.uuid4().hex+'.md'),text.encode('utf-8'))
        atomic_bytes(self.path / "handoff.md", text.encode("utf-8"))
