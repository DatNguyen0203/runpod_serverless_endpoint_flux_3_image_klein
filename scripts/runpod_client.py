#!/usr/bin/env python3
"""Drive a deployed RunPod Serverless endpoint from the command line.

Configuration comes from the same `.env` file the handler reads, so there is no
`export`/`source` dance:

    cp .env.example .env        # set RUNPOD_API_KEY + RUNPOD_ENDPOINT_ID
    python scripts/runpod_client.py run --input test_input.json
    python scripts/runpod_client.py status <job_id> --watch
    python scripts/runpod_client.py logs <job_id>

Uses only the standard library (urllib) so it runs on a bare local interpreter
without `pip install`. Base64 images in the response are decoded into --out-dir.
"""

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from _dotenv import find_and_load, load_dotenv  # noqa: E402  (needs REPO_ROOT on sys.path)

# Same `.env` as handler.py / scripts/seed_volume.py. Real env vars win, so this
# is a no-op on a worker and only affects local runs. `ENV_FILE` points at an
# explicit file instead of searching, which tests use so they never touch the
# repo's `.env`.
ENV_PATH = None
if os.environ.get("ENV_FILE"):
    ENV_PATH = os.path.abspath(os.environ["ENV_FILE"])
    if not os.path.isfile(ENV_PATH):
        print(f"ERROR: ENV_FILE={ENV_PATH} does not exist", file=sys.stderr)
        raise SystemExit(2)
    load_dotenv(ENV_PATH)
else:
    ENV_PATH = find_and_load(REPO_ROOT)

DEFAULT_BASE = "https://api.runpod.ai/v2"
TERMINAL_STATUSES = ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT")


def _config():
    """Return ``(api_key, endpoint_id, api_base)`` from the environment or `.env`."""
    key = (os.environ.get("RUNPOD_API_KEY") or "").strip()
    endpoint = (os.environ.get("RUNPOD_ENDPOINT_ID") or os.environ.get("ENDPOINT_ID") or "").strip()
    base = (os.environ.get("RUNPOD_API_BASE") or DEFAULT_BASE).rstrip("/")
    missing = [
        name
        for name, value in (("RUNPOD_API_KEY", key), ("RUNPOD_ENDPOINT_ID", endpoint))
        if not value
    ]
    if missing:
        where = f"loaded {ENV_PATH}" if ENV_PATH else f"no .env found from {REPO_ROOT} upward"
        print(
            f"ERROR: {' and '.join(missing)} not set ({where}). Add them to .env "
            "(cp .env.example .env) or export them.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return key, endpoint, base


def _call(key, base, endpoint, path, payload=None, method=None, timeout=60):
    """Perform one authenticated request against ``<base>/<endpoint>/<path>``."""
    url = f"{base}/{endpoint}/{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method or ("POST" if data else "GET"))
    request.add_header("authorization", f"Bearer {key}")
    if data is not None:
        request.add_header("content-type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code} {url}\n{detail}", file=sys.stderr)
        raise SystemExit(1)
    except urllib.error.URLError as exc:
        print(f"network error talking to {url}: {exc.reason}", file=sys.stderr)
        raise SystemExit(1)
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        print(f"non-JSON response from {url}:\n{body}", file=sys.stderr)
        raise SystemExit(1)


def _load_input(path, prompt):
    """Build the request body from ``--prompt``, ``--input`` or stdin (``-``)."""
    if prompt is not None:
        return {"input": {"prompt": prompt}}
    if path == "-":
        return json.load(sys.stdin)
    if not os.path.isfile(path):
        print(
            f"ERROR: input file not found: {path} (use --prompt for an inline prompt)",
            file=sys.stderr,
        )
        raise SystemExit(2)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_images(images, job_id, out_dir):
    """Decode ``data:image/...;base64,...`` entries into ``out_dir``; return paths."""
    saved = []
    for index, item in enumerate(images):
        if not (isinstance(item, str) and item.startswith("data:")):
            continue
        header, _, encoded = item.partition(",")
        ext = "webp"
        if "image/" in header:
            ext = header.split("image/", 1)[1].split(";")[0].split("+")[0] or ext
        ext = "jpg" if ext == "jpeg" else ext
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{job_id or 'job'}_{index}.{ext}")
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(encoded))
        saved.append(path)
    return saved


def report(output, job_id, out_dir):
    """Print metadata (never the base64 blobs) and save any inline images."""
    if not isinstance(output, dict):
        print(output)
        return
    if output.get("error"):
        print(f"ERROR: {output['error']}", file=sys.stderr)
        return
    images = output.get("images") or []
    metadata = {k: v for k, v in output.items() if k != "images"}
    print(json.dumps(metadata, indent=2))
    print(f"images: {len(images)} (storage={output.get('storage', '?')})")
    for path in _save_images(images, job_id, out_dir):
        print(f"  saved {path}")
    for item in images:
        if not (isinstance(item, str) and item.startswith("data:")):
            print(f"  {item}")



def _result_exit_code(result):
    output = result.get("output")
    if result.get("error") or (isinstance(output, dict) and output.get("error")):
        return 1
    return 0 if result.get("status") == "COMPLETED" else 1

def cmd_run(args):
    key, endpoint, base = _config()
    payload = _load_input(args.input, args.prompt)
    path = "runsync" if args.sync else "run"
    print(f"POST {path} -> endpoint {endpoint}", file=sys.stderr)
    result = _call(key, base, endpoint, path, payload, timeout=args.timeout)
    job_id = result.get("id") or ""
    summary = {k: result[k] for k in ("id", "status", "error") if result.get(k) is not None}
    print(json.dumps(summary or result))
    if args.sync:
        if result.get("output") is not None:
            report(result["output"], job_id, args.out_dir)
        if result.get("status") not in TERMINAL_STATUSES and job_id:
            print(
                f"job is pending; next: python scripts/runpod_client.py status {job_id} --watch",
                file=sys.stderr,
            )
        return _result_exit_code(result)
    elif job_id:
        print(
            f"queued; next: python scripts/runpod_client.py status {job_id} --watch",
            file=sys.stderr,
        )
    return 1 if result.get("error") or result.get("status") in ("FAILED", "CANCELLED", "TIMED_OUT") else 0


QUEUE_HINT = (
    "no worker has taken the job yet. A cold start means: pull the image (~12 GB), start the "
    "container, then load the model. Check the endpoint's Workers tab for 'initializing' vs "
    "'waiting for GPU capacity', that Max workers > 0, and that the network volume is attached. "
    "Queue time does not count against executionTimeout."
)


def cmd_status(args):
    key, endpoint, base = _config()
    started = time.time()
    deadline = started + args.timeout
    hinted = False
    while True:
        result = _call(key, base, endpoint, f"status/{args.job_id}")
        status = result.get("status", "?")
        if not args.watch or status in TERMINAL_STATUSES:
            break
        delay = result.get("delayTime")
        waited = f" (queued {delay / 1000:.0f}s)" if isinstance(delay, (int, float)) else ""
        print(f"[{time.strftime('%H:%M:%S')}] {status}{waited}", file=sys.stderr, flush=True)
        elapsed = time.time() - started
        if status == "IN_QUEUE" and not hinted and 0 < args.queue_hint_after <= elapsed:
            print(f"hint: after {int(elapsed)}s, {QUEUE_HINT}", file=sys.stderr, flush=True)
            hinted = True
        if time.time() + args.interval > deadline:
            print("ERROR: timed out waiting for the job to finish", file=sys.stderr)
            return 1
        time.sleep(args.interval)
    metadata = {k: v for k, v in result.items() if k != "output"}
    print(json.dumps(metadata, indent=2))
    if result.get("output"):
        report(result["output"], args.job_id, args.out_dir)
    return _result_exit_code(result)


def _stream_once(key, base, endpoint, job_id, timeout):
    """Drain one SSE connection; return the last status seen (``None`` if none)."""
    url = f"{base}/{endpoint}/stream/{job_id}"
    request = urllib.request.Request(url)
    request.add_header("authorization", f"Bearer {key}")
    request.add_header("accept", "text/event-stream")
    last_status = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line in ("", "[DONE]", "---"):
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    print(line, flush=True)
                    continue
                message = event.get("output") or event.get("error") or ""
                status = event.get("status", "")
                last_status = status or last_status
                print(f"[{status}] {message}" if message else f"[{status}]", flush=True)
                if status in TERMINAL_STATUSES:
                    break
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code} {url}\n{detail}", file=sys.stderr)
        raise SystemExit(1)
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"stream closed: {getattr(exc, 'reason', exc)}", file=sys.stderr)
    return last_status


def cmd_logs(args):
    """Stream worker stdout; keep reconnecting while the job is not terminal."""
    key, endpoint, base = _config()
    hinted = False
    while True:
        status = _stream_once(key, base, endpoint, args.job_id, args.timeout)
        if status == "IN_QUEUE" and not hinted:
            print(
                "hint: the job is queued, so the worker has not started and has no logs yet "
                "(image pull / model download happen inside the worker).",
                file=sys.stderr,
                flush=True,
            )
            hinted = True
        if args.once or status in TERMINAL_STATUSES:
            return 0
        current = _call(key, base, endpoint, f"status/{args.job_id}").get("status")
        if current in TERMINAL_STATUSES:
            return 0
        time.sleep(args.interval)


def cmd_cancel(args):
    key, endpoint, base = _config()
    result = _call(key, base, endpoint, f"cancel/{args.job_id}", payload={})
    print(json.dumps({k: result[k] for k in ("id", "status") if result.get(k) is not None}))
    return 0


def cmd_health(args):
    key, endpoint, base = _config()
    print(json.dumps(_call(key, base, endpoint, "health"), indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="submit a job (async /run by default)")
    run.add_argument("--input", default="test_input.json", help="request JSON file, or - for stdin")
    run.add_argument("--prompt", default=None, help="inline prompt instead of --input")
    run.add_argument("--sync", action="store_true", help="use /runsync (warm worker only)")
    run.add_argument("--out-dir", default="outputs", help="where base64 images are written")
    run.add_argument("--timeout", type=int, default=3600, help="HTTP timeout in seconds")
    run.set_defaults(func=cmd_run)

    status = sub.add_parser("status", help="poll a job and print/save its output")
    status.add_argument("job_id")
    status.add_argument("--watch", action="store_true", help="poll until a terminal status")
    status.add_argument("--interval", type=int, default=20, help="seconds between polls")
    status.add_argument("--timeout", type=int, default=3900, help="give up after this many seconds")
    status.add_argument("--out-dir", default="outputs", help="where base64 images are written")
    status.add_argument(
        "--queue-hint-after",
        type=int,
        default=90,
        metavar="SECONDS",
        help="explain a long queue wait after this many seconds (0 disables)",
    )
    status.set_defaults(func=cmd_status)

    logs = sub.add_parser("logs", help="stream worker logs for a job (follows by default)")
    logs.add_argument("job_id")
    logs.add_argument("--once", action="store_true", help="exit when the stream closes")
    logs.add_argument("--interval", type=int, default=10, help="seconds between reconnects")
    logs.add_argument("--timeout", type=int, default=300, help="per-connection read timeout")
    logs.set_defaults(func=cmd_logs)

    cancel = sub.add_parser("cancel", help="cancel a queued/running job")
    cancel.add_argument("job_id")
    cancel.set_defaults(func=cmd_cancel)

    health = sub.add_parser("health", help="show endpoint health (workers, queue)")
    health.set_defaults(func=cmd_health)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
