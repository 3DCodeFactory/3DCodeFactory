import hashlib
import json
import os
from pathlib import Path


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def hash_value(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        f.write(encode(value) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text())


class Pending(RuntimeError):
    """A request may have executed. Keep its marker and reconcile before resuming."""


class Ledger:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def call(self, name, payload, fn):
        key = hash_value(payload)
        directory = self.root / name
        directory.mkdir(parents=True, exist_ok=True)
        request = directory / "request.json"
        result = directory / "result.json"
        if request.exists():
            if read(request)["fingerprint"] != key:
                raise ValueError(f"Inputs changed for {name}; use a new run directory")
        if result.exists():
            receipt = read(result)
            if receipt["fingerprint"] != key:
                raise ValueError("Result fingerprint mismatch")
            for file, expected in receipt.get("files", {}).items():
                if not Path(file).is_file() or sha(file) != expected:
                    raise ValueError(f"Cached output changed: {file}")
            return receipt["value"]
        if request.exists():
            raise Pending(f"Unresolved operation {directory}; reconcile, do not delete/replay blindly")
        save(request, {"fingerprint": key, "payload": payload, "status": "started"})
        value = fn(directory)
        files = {}
        for p in directory.rglob("*"):
            if p.is_file() and p.name not in {"request.json", "result.json"}:
                files[str(p.resolve())] = sha(p)
        save(result, {"fingerprint": key, "value": value, "files": files})
        return value


def reconcile(directory, candidate):
    """Adopt a retained completed response; never invoke a provider or runtime."""
    directory = Path(directory).resolve()
    candidate = Path(candidate).resolve()
    if not candidate.is_relative_to(directory) or candidate.name in {"request.json", "result.json"}:
        raise ValueError("Candidate must be a retained response inside the operation directory")
    if (directory / "result.json").exists():
        raise ValueError("Operation already completed")
    request = read(directory / "request.json")
    value = read(candidate)
    if "choices" in value:
        choice = value["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("Cannot adopt an incomplete chat response")
        from .provider import parse_json
        value = parse_json(choice["message"]["content"])
    if not isinstance(value, dict):
        raise ValueError("Completed response must be a JSON object")
    files = {str(p): sha(p) for p in directory.rglob("*") if p.is_file() and p.name not in {"request.json", "result.json"}}
    save(directory / "result.json", {"fingerprint": request["fingerprint"], "value": value, "files": files,
                                      "reconciled_from": str(candidate)})
