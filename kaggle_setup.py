"""Paths and shared settings for running EPIC-A parts on Kaggle (and still on Colab).

On Kaggle the data you add as inputs is read-only under /kaggle/input. prepare_root() copies
every input that looks like an EPIC-A folder (it holds stage4b, stage5a, params, part9_decoded or
part10_review) into one writable folder, /kaggle/working/EPIC-A, without overwriting files that
are already there. Checkpoints written there become part of the notebook's output, so the next
session can add that output as an input and continue where this one stopped.
On Colab nothing is copied and ROOT stays /content/drive/MyDrive/EPIC-A.
"""
import os, json, shutil

KNOWN = ("stage4b", "stage5a", "params", "part9_decoded", "part10_review", "part3_baselines", "part11_decoded")
COLAB_ROOT = "/content/drive/MyDrive/EPIC-A"
KAGGLE_ROOT = "/kaggle/working/EPIC-A"


def on_kaggle():
    return os.path.isdir("/kaggle/input")


def find_inputs(base="/kaggle/input", max_depth=5):
    """Folders under base that hold at least one of the EPIC-A subfolders."""
    found = []
    base_depth = base.rstrip("/").count("/")
    for dp, dn, _ in os.walk(base):
        if dp.count("/") - base_depth >= max_depth:
            dn[:] = []
            continue
        if any(k in dn for k in KNOWN):
            found.append(dp)
            dn[:] = []          # do not descend into a found EPIC-A folder
    return sorted(found)


def prepare_root(root=None, log=print):
    root = root or os.environ.get("EPIC_ROOT")
    if not on_kaggle():
        return root or COLAB_ROOT
    root = root or KAGGLE_ROOT
    os.makedirs(root, exist_ok=True)
    srcs = find_inputs()
    assert srcs, ("No EPIC-A data found under /kaggle/input. Add your data dataset with "
                  "'Add Input'; it must contain stage4b/ and stage5a/ (for example EPIC-A/stage4b/...).")
    for src in srcs:
        n = 0
        for dp, _, fn in os.walk(src):
            rel = os.path.relpath(dp, src)
            os.makedirs(os.path.join(root, rel), exist_ok=True)
            for f in fn:
                dst = os.path.join(root, rel, f)
                if not os.path.exists(dst):
                    shutil.copy2(os.path.join(dp, f), dst); n += 1
        log(f"copied {n} new files from {src}")
    os.environ["EPIC_ROOT"] = root
    return root


def load_params(root, log=print):
    """CERT[(profile, alpha)] and SAL[(profile, alpha)], as the Part 5 setup cell builds them.

    Reads params/epic_params.json (written in Colab by export_for_kaggle.py). Without it, CERT comes
    from stage5a/certified.json and SAL is re-tuned with epic_a6.tune_salad, which is quick only if
    part3_baselines/ckpt was uploaded too (otherwise it takes hours on CPU)."""
    p = os.path.join(root, "params", "epic_params.json")
    if os.path.exists(p):
        d = json.load(open(p))
        def unpack(m):
            return {(k.split("_")[0], float(k.split("_")[1])): v for k, v in m.items()}
        CERT, SAL = unpack(d["CERT"]), unpack(d["SAL"])
        log(f"CERT and SAL read from {p}")
        return CERT, SAL
    cert = json.load(open(os.path.join(root, "stage5a", "certified.json")))
    CERT = {(pr, a): {k: v for k, v in cert[f"{a}_{pr}"].items() if k != "passed"}
            for pr in ("D30", "C300") for a in (0.1, 0.01) if f"{a}_{pr}" in cert}
    import epic_a6 as X
    log("params/epic_params.json not found: re-tuning SALAD (slow without part3_baselines/ckpt)")
    SAL = {}
    for (pr, a) in CERT:
        g = os.path.join(root, "stage4b", f"bler_grid_{pr}.npz")
        _, SAL[(pr, a)], _ = X.tune_salad(g, a, cache_dir=os.path.join(root, "part3_baselines", "ckpt"),
                                          log=lambda *x: None)
    return CERT, SAL
