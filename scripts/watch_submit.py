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
    api.authenticate()
    t0 = time.time()
    status = None
    while time.time() - t0 < 12 * 3600:
        try:
            r = api.kernels_status(kernel)
            status = str(getattr(r, "status", r)).lower()
        except Exception as e:  # transient API errors: keep polling
            status = f"poll error {e!r}"[:120]
        print(time.strftime("%H:%M:%S"), kernel, status, flush=True)
        if "complete" in status or "error" in status or "cancel" in status:
            break
        time.sleep(60)
    if "complete" not in (status or ""):
        print("not complete, no submission:", status)
        return 2
    files = api.kernels_output(kernel, path=f"build/out_{kernel.split('/')[1]}", file_pattern="submission.csv")
    print("output:", files)
    if not submit:
        return 0
    r = api.competition_submit_code(file_name="submission.csv", message=message, competition=COMP, kernel=kernel,
                                    kernel_version=version)
    print("submitted", r)
    for s in api.competition_submissions(COMP)[:3]:
        print(s.ref, s.date, s.status, s.description[:80])
    return 0


if __name__ == "__main__":
    sys.exit(main())
