"""Wait for a pushed Kaggle kernel version to finish, check it wrote submission.csv, then submit that version.

    python scripts/watch_submit.py govindmulchandani/<slug> <version> "<message>" [--no-submit]

Polls every 60 s (up to 12 h). Exits non-zero, without submitting, if the run errors or has no submission.csv.
"""
import sys
import time

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "enveda-CASMI26-molecule-id-mass-spectra"


def main():
    kernel, version, message = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    submit = "--no-submit" not in sys.argv
    api = KaggleApi()
    t0 = time.time()
    while True:  # the client exits on auth failures; Kaggle's API has refused valid tokens for minutes at a time
        try:
            api.authenticate()
            break
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt) or time.time() - t0 > 12 * 3600:
                raise
            print(time.strftime("%H:%M:%S"), "authenticate failed:", repr(e)[:120], flush=True)
            time.sleep(120)
    status = None
    while time.time() - t0 < 12 * 3600:
        try:
            r = api.kernels_status(kernel)
            status = str(getattr(r, "status", r)).lower()
        except BaseException as e:  # transient API errors (and the client's SystemExit on auth failures): keep polling
            if isinstance(e, KeyboardInterrupt):
                raise
            print(time.strftime("%H:%M:%S"), kernel, "poll failed:", repr(e)[:120], flush=True)
            status = None
            time.sleep(120)
            continue
        print(time.strftime("%H:%M:%S"), kernel, status, flush=True)
        if status.endswith(("complete", "error", "cancelrequested", "cancelacknowledged")):
            break
        time.sleep(60)
    if "complete" not in (status or ""):
        print("not complete, no submission:", status)
        return 2
    files = None
    for attempt in range(30):
        try:
            files = api.kernels_output(kernel, path=f"build/out_{kernel.split('/')[1]}", file_pattern=r"(submission\.csv|.*\.log)$")
            break
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            print(time.strftime("%H:%M:%S"), "output download failed:", repr(e)[:120], flush=True)
            time.sleep(120)
    print("output:", files)
    if not files or not any(str(f).endswith("submission.csv") for f in files[0]):
        print("no submission.csv in the output, no submission")
        return 6
    if not submit:
        return 0
    for attempt in range(30):
        try:
            r = api.competition_submit_code(file_name="submission.csv", message=message, competition=COMP,
                                            kernel=kernel, kernel_version=version)
            break
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            print(time.strftime("%H:%M:%S"), "submit failed:", repr(e)[:200], flush=True)
            resp = getattr(e, "response", None)
            if resp is not None and getattr(resp, "status_code", 0) == 400:  # a real refusal: do not retry
                print(getattr(resp, "text", "")[:500])
                return 4
            time.sleep(120)
    else:
        return 5
    print("submitted", r)
    for s in api.competition_submissions(COMP)[:3]:
        print(s.ref, s.date, s.status, s.description[:80])
    return 0


if __name__ == "__main__":
    sys.exit(main())
