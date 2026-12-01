"""Push a built kernel once a GPU batch slot is free (Kaggle allows 2), then wait for it and submit it.

    python scripts/push_when_free.py <slug> "<submission message>" [--no-submit]
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(ROOT / ".venv/Scripts/kaggle.exe")


def main():
    slug, message = sys.argv[1], sys.argv[2]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    while True:
        r = subprocess.run([KAGGLE, "kernels", "push", "-p", str(ROOT / "build" / f"kaggle_{slug}")],
                           capture_output=True, text=True, env=env)
        out = (r.stdout + r.stderr).strip()
        print(time.strftime("%H:%M:%S"), out, flush=True)
        m = re.search(r"Kernel version (\d+) successfully pushed", out)
        if m:
            version = m.group(1)
            break
        if "GPU session count" not in out or time.time() - t0 > 10 * 3600:
            return 3
        time.sleep(120)
    args = [sys.executable, str(ROOT / "scripts/watch_submit.py"), f"govindmulchandani/{slug}", version, message]
    args += [a for a in sys.argv[3:] if a == "--no-submit"]
    return subprocess.call(args, env=env)


if __name__ == "__main__":
    sys.exit(main())
