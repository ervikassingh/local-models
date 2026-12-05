"""Load a local .env into the process environment.

HF libraries read HF_TOKEN from the environment at request time, so importing
this package before a Hub call is enough for scripts run from the project root.
"""

import os
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    env_file = Path(path)
    if not env_file.is_file():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
