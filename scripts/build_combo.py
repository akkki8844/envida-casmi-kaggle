"""Stack two public CASMI26 notebooks' gains into one private kernel.

A (--mode vt): adityaraj0612 exp355 (0.514: 0.511 bedrock + ICEBERG/GLACIER forward-model isomer rerank) with its
  virtual-NP-tier cell replaced by ishankarnick's (0.512: same VT cell + parent-spectrum evidence, needs casmi26-vtpid).
B (--mode ice): ishankarnick's 0.512 parent-spectrum notebook with exp355's ICE+GL cell appended (needs the
  glacier and iceberg datasets).

Code cells are copied byte for byte; outputs cleared; dataset versions pinned to the current versions; compact JSON
(Kaggle refuses kernel sources of 1 MiB or more).

    python scripts/build_combo.py --mode vt --slug envida-x355-ps
    python scripts/build_combo.py --mode ice --slug envida-ps512-ice
"""
import argparse
import glob
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "govindmulchandani"
X355 = "adityaraj0612_casmi26-exp355-0511-icegl-only"
PS512 = "ishankarnick_casmi26-lb-0-512-parent-spectrum-evidence"
VT_MARK = "# ===== VIRTUAL NATURAL-PRODUCT TIER (casmi26-vt0) ====="
ICE_MARK = "# ===== Forward MS/MS Isomer Fusion: ICEBERG 2.1 + GLACIER"


def load(d):
    nb = json.loads(Path(glob.glob(str(ROOT / "data/ext_nb" / d / "*.ipynb"))[0]).read_text(encoding="utf8"))
    meta = json.loads((ROOT / "data/ext_nb" / d / "kernel-metadata.json").read_text(encoding="utf8"))
    return nb, meta


def src(c):
    return "".join(c["source"])


def one(nb, mark):
    hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and src(c).startswith(mark)]
    assert len(hits) == 1, (mark, hits)
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["vt", "ice"], required=True)
    ap.add_argument("--slug", required=True)
    a = ap.parse_args()
    x, xm = load(X355)
    p, pm = load(PS512)
    if a.mode == "vt":
        nb, meta = x, xm
        i = one(nb, VT_MARK)
        nb["cells"][i] = json.loads(json.dumps(p["cells"][one(p, VT_MARK)]))
        assert one(nb, ICE_MARK) > i  # the isomer rerank still runs after the tier
        extra = [d for d in pm["dataset_sources"] if d not in xm["dataset_sources"]]
        note = ("exp355 (adityaraj0612, public 0.514) with its virtual-NP-tier cell replaced by ishankarnick's "
                "parent-spectrum-evidence version (public 0.512)")
    else:
        nb, meta = p, pm
        ice = json.loads(json.dumps(x["cells"][one(x, ICE_MARK)]))
        nb["cells"].append(ice)
        extra = [d for d in xm["dataset_sources"] if d not in pm["dataset_sources"]]
        note = ("ishankarnick parent-spectrum evidence (public 0.512) with exp355's ICEBERG 2.1 + GLACIER isomer "
                "rerank cell (adityaraj0612, public 0.514) appended")
    print("extra datasets:", extra)
    meta["dataset_sources"] = meta["dataset_sources"] + extra
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": [f"**envida variant.** {note}.\n"]})
    meta.pop("id_no", None)
    meta.update(id=f"{USER}/{a.slug}", title=a.slug.replace("-", " "), code_file="notebook.ipynb", is_private=True,
                keywords=[])
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    pinned = []
    for s in meta["dataset_sources"]:
        o, sl = s.split("/")[:2]
        hits = [d for d in api.dataset_list(search=sl, user=o) if str(d.ref) == f"{o}/{sl}"]
        assert hits and hits[0].current_version_number, s
        pinned.append(f"{o}/{sl}/{hits[0].current_version_number}")
    meta["dataset_sources"] = pinned
    print("pinned:", pinned)
    out = ROOT / "build" / f"kaggle_{a.slug}"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    (out / "notebook.ipynb").write_text(json.dumps(nb, separators=(",", ":")), encoding="utf8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    size = (out / "notebook.ipynb").stat().st_size
    assert size < 1048576, size
    print(f"built {out}: {len(nb['cells'])} cells, {size:,} bytes")


if __name__ == "__main__":
    main()
