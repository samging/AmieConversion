"""One Python environment's worker: module functions called by name, one request at a time.

The JVM starts `python -E -s amieconv/worker.py` in an environment and writes one JSON object per line to its stdin:

    {"id": 1, "init": {"paths": ["<dirs to import from>"]}}
    {"id": 2, "module": "amieconv.digest", "function": "onnx", "kwargs": {"path": "/m/model.onnx"}}

and reads one JSON object per line from its stdout:

    {"id": 2, "result": {...}}
    {"id": 2, "error": {"type": "KeyError", "message": "...", "trace": "..."}}

Everything else a library prints, Python or native, goes to stderr: file descriptor 1 is moved to 2 before anything is
imported, and the answers go to a copy of the original stdout. A function is called with keyword arguments only; what
it returns must be JSON (dicts, lists, strings, numbers, booleans, None).
"""
import gc
import importlib
import json
import os
import sys
import traceback


def _answers():
    """The original stdout, for answers; fd 1 (print, C libraries) goes to stderr from here on."""
    out = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return out


def _call(request: dict):
    module = importlib.import_module(request["module"])
    function = getattr(module, request["function"], None)
    if function is None or request["function"].startswith("_"):
        raise AttributeError(f"{request['module']} has no function {request['function']}")
    return function(**(request.get("kwargs") or {}))


def main() -> int:
    answers = _answers()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        rid = request.get("id")
        try:
            if "init" in request:
                for path in reversed(request["init"].get("paths", [])):
                    if path not in sys.path:
                        sys.path.insert(0, path)
                answer = {"id": rid, "result": {"python": sys.version.split()[0], "executable": sys.executable}}
            else:
                answer = {"id": rid, "result": _call(request)}
        except (Exception, SystemExit) as e:  # every failure, a library's sys.exit too, is the caller's to see
            answer = {"id": rid, "error": {
                "type": type(e).__name__,
                "message": str(e),
                "trace": "".join(traceback.format_exception(e))[-8000:],
            }}
        finally:
            gc.collect()
        answers.write(json.dumps(answer) + "\n")
        answers.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
