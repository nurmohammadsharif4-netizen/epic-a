"""Checkpoints on Drive: every finished unit of work is saved as a .pkl and reused."""
import gzip, hashlib, json, os, pickle


def key(**kw):
    s = json.dumps({k: (list(v) if isinstance(v, (range, tuple)) else v) for k, v in sorted(kw.items())},
                   sort_keys=True, default=str)
    return hashlib.md5(s.encode()).hexdigest()[:10]


def cached(path, fn):
    """Load path if it exists, else compute fn(), save it atomically and return it."""
    if path and os.path.exists(path):
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    r = fn()
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with gzip.open(path + ".tmp", "wb") as f:
            pickle.dump(r, f)
        os.replace(path + ".tmp", path)
    return r
