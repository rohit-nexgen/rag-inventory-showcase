#!/usr/bin/env python3
"""Generate a local demo API key and store it OUTSIDE the repository.

Default location: ~/.config/rag-inventory-showcase/api_keys (override with
--file or the RAG_API_KEYS_FILE environment variable). The file is created with
0600 permissions. One key per line; '#' starts a comment.

Usage:
    python api/scripts/generate_demo_key.py            # append a new key
    python api/scripts/generate_demo_key.py --show     # list key file path only
"""

from __future__ import annotations

import argparse
import os
import secrets
from pathlib import Path

DEFAULT_KEY_FILE = Path.home() / ".config" / "rag-inventory-showcase" / "api_keys"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=os.environ.get("RAG_API_KEYS_FILE", str(DEFAULT_KEY_FILE)))
    parser.add_argument("--label", default="demo", help="comment label written next to the key")
    parser.add_argument("--show", action="store_true", help="only print the key file location")
    args = parser.parse_args()

    path = Path(args.file).expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[2]
    if repo_root in path.parents:
        parser.error(f"Refusing to write keys inside the repository ({repo_root}). Choose a path outside it.")
    if args.show:
        print(path)
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    key = "demo_" + secrets.token_urlsafe(32)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(f"# {args.label}\n{key}\n")
    os.chmod(path, 0o600)
    print(f"Key file: {path}")
    print(f"New demo API key: {key}")
    print("Send it as the X-API-Key header. Restart the API if it is already running.")


if __name__ == "__main__":
    main()
