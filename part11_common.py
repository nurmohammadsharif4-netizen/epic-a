"""Part 11 shared code: decoded closed-loop runs in chunks of users, each chunk saved when it finishes.

decoded_runs() runs each (target, method) on the same traffic twice, with table outcomes and with every
slot decoded by Sionna (epic_dec), split into CHUNKS chunks of NU / CHUNKS users (seeds 0..CHUNKS-1).
A whole run saved earlier under the same name (Part 11's first version, or cell 9.3 for TDL-D with the
paper's tables) is reused instead.
"""
import os, time
import numpy as np, pandas as pd
import ckpt, epic_rev as R, epic_dec as D

NU, NS, CHUNKS = 200, 1000, 4        # 200 users x 1000 slots = 200,000 slots per run, as on TDL-D in Part 9


def merge(frames):
    """Adds up the chunks' error, slot, bit, DM-RS and predicted-error counts per group."""
    d = pd.concat(frames, ignore_index=True)
    d["bits"] = d.goodput_kbit_per_slot * d.n; d["dm"] = d.dmrs_symbols * d.n; d["pe"] = d.predicted_bler * d.n
    s = d.groupby(["policy", "group"], sort=False)[["n", "err", "bits", "dm", "pe"]].sum().reset_index()
    return pd.DataFrame(dict(policy=s.policy, group=s.group, n=s.n, err=s.err, bler=s.err / s.n,
                             goodput_kbit_per_slot=s.bits / s.n, dmrs_symbols=s.dm / s.n, predicted_bler=s.pe / s.n))


def summary(f, a):
    g = f[f.group != "all"].set_index("group")
    ci = 1.96 * np.sqrt(g.bler * (1 - g.bler) / g.n)
    w = g.bler.idxmax(); al = f[f.group == "all"].iloc[0]
    return dict(worst_group=w, worst_bler=g.bler[w], worst_ci=ci[w],
                verdict="meets" if (g.bler + ci).max() <= a else ("misses" if (g.bler - ci).max() > a else "not resolved"),
                worst_table_bler_same_decisions=g.predicted_bler[w], pooled_bler=al.bler,
                pooled_table_bler_same_decisions=al.predicted_bler,
                goodput=al.goodput_kbit_per_slot, dmrs_symbols=al.dmrs_symbols)


def decoded_runs(root, CERT, SAL, prof, T, policies, tag, modes=("tables", "decoded")):
    out11, part9 = f"{root}/part11_decoded/ckpt", f"{root}/part9_decoded/ckpt"
    os.makedirs(out11, exist_ok=True)
    rows = []
    for a in (0.1, 0.01):
        for p in policies:
            pname = "".join(c if c.isalnum() else "_" for c in p)
            for mode in modes:
                name = f"{tag}_{prof}_{mode}_{a}_{pname}"
                full = [f"{out11}/{name}.pkl"] + ([f"{part9}/{mode}_{a}_{pname}.pkl"] if tag == "lin" and prof == "D30" else [])
                full = [f for f in full if os.path.exists(f)]
                if full:
                    print(f"{prof}, target {a}, {p}, {mode}: saved earlier ({os.path.basename(full[0])})", flush=True)
                    rows.append(dict(profile=prof, target=a, policy=p, outcomes=mode, **summary(ckpt.cached(full[0], None), a)))
                    continue
                frames = []
                for k in range(CHUNKS):
                    path = f"{out11}/{name}_chunk{k}.pkl"
                    args = R._common(a, CERT[(prof, a)], SAL[(prof, a)], k, policies=[p])
                    args.update(n_users=NU // CHUNKS, n_slots=NS, diag=False)
                    done = os.path.exists(path); t0 = time.time()
                    frames.append(ckpt.cached(path, lambda: pd.DataFrame(
                        D.run(T, decoder=D.Decoder(T, prof) if mode == "decoded" else None, **args))))
                    if not done:
                        print(f"{prof}, target {a}, {p}, {mode}, chunk {k + 1}/{CHUNKS}: {time.time() - t0:.0f} s", flush=True)
                rows.append(dict(profile=prof, target=a, policy=p, outcomes=mode, **summary(merge(frames), a)))
    return pd.DataFrame(rows)
