"""Minimal `.env` loader for local development.

No third-party dependency (keeps the Dockerfile pin set unchanged). Reads a
`.env` file found from a start directory upward and exports `KEY=VALUE` pairs
into `os.environ` **without overriding** variables that are already set -- so
RunPod-injected env always wins and behavior is unchanged when no `.env` exists.

Format: one `KEY=VALUE` per line. Blank lines and lines starting with `#` are
ignored; an optional `export ` prefix is stripped; a value may be wrapped in
matching single or double quotes.
"""

import os

__all__ = ["parse_env", "load_dotenv", "find_and_load"]


def parse_env(text):
    """Return ``[(key, value), ...]`` parsed from the contents of a `.env` file."""
    pairs = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        pairs.append((key, value))
    return pairs


def load_dotenv(path):
    """Load ``path`` into ``os.environ`` without overriding existing variables."""
    with open(path, "r", encoding="utf-8") as f:
        pairs = parse_env(f.read())
    for key, value in pairs:
        os.environ.setdefault(key, value)
    return path


def find_and_load(start=None):
    """Find the nearest `.env` from ``start`` upward and load it; return its path or ``None``."""
    current = os.path.abspath(start or os.getcwd())
    while True:
        candidate = os.path.join(current, ".env")
        if os.path.isfile(candidate):
            return load_dotenv(candidate)
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent
