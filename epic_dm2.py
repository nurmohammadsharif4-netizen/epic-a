import os, json, time
import numpy as np

SPECS = [(1, 2, 0), (1, 2, 1), (2, 1, 1), (2, 1, 3)]
_links = {}

def link(spec, mcs, cfg):
    from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter, PUSCHReceiver
    key = (spec, mcs)
    if key not in _links:
        ct, ln, ap = spec
        c = PUSCHConfig()
        c.carrier.subcarrier_spacing = cfg["scs_khz"]
        c.carrier.n_size_grid = cfg["n_prb"]
        c.dmrs.config_type = ct
        c.dmrs.length = ln
        c.dmrs.additional_position = ap
        c.tb.mcs_index = mcs
        tx = PUSCHTransmitter(c)
        rx = PUSCHReceiver(tx, return_tb_crc_status=True)
        _links[key] = (tx, rx, int(tx._tb_size), len(c.dmrs_symbol_indices))
    return _links[key]

def simulate(speed_kmh, snr_db, spec, mcs, n, cfg):
    import torch
    import sionna.phy as sp
    from sionna.phy.channel.tr38901 import TDL
    from sionna.phy.channel import OFDMChannel
    tx, rx, _, _ = link(spec, mcs, cfg)
    v = speed_kmh / 3.6
    tdl = TDL(cfg["tdl_model"], delay_spread=cfg["delay_spread"], carrier_frequency=cfg["carrier_frequency"],
              min_speed=v, max_speed=v, num_rx_ant=cfg["num_rx_ant"])
    ch = OFDMChannel(tdl, tx.resource_grid, normalize_channel=True)
    no = torch.tensor(10 ** (-snr_db / 10), device=sp.config.device)
    with torch.no_grad():
        x, _ = tx(n)
        _, crc = rx(ch(x, no), no)
    return int((~crc).sum())

def point(speed, snr, spec, m, cfg):
    n_err, n = 0, 0
    while True:
        n_err += simulate(speed, snr, spec, m, cfg["batch"], cfg); n += cfg["batch"]
        if n < cfg["min_slots"]:
            continue
        bler = n_err / n
        if not (cfg["refine_low"] <= bler <= cfg["refine_high"]) and n_err > 0:
            return bler, n
        if n_err == 0 and n >= cfg["min_slots"]:
            return 0.0, n
        if n_err >= cfg["target_errors"] or n >= cfg["max_slots"]:
            return bler, n

def grid(out_dir, profile="D30", specs=SPECS, log=print):
    import epic_grid2 as G2
    cfg = dict(G2.CFG2); cfg.update(G2.PROFILES[profile])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"bler_grid_{profile}_dmrs_extra.npz")
    S, Q, M = (len(cfg[k]) for k in ("speeds_kmh", "snr_db", "mcs")); A = len(specs)
    if os.path.exists(path):
        d = np.load(path); bler, nsl = d["bler"], d["n_slots"]
    else:
        bler, nsl = np.full((S, Q, A, M), np.nan), np.zeros((S, Q, A, M))
    tbs = np.array([[link(sp_, m, cfg)[2] for m in cfg["mcs"]] for sp_ in specs])
    nsym = [link(sp_, cfg["mcs"][0], cfg)[3] for sp_ in specs]
    cfg_out = dict(cfg, dmrs_specs=[list(s) for s in specs], dmrs_add_pos=[k - 1 for k in nsym])
    for si, v in enumerate(cfg["speeds_kmh"]):
        for ai, spec in enumerate(specs):
            if not np.isnan(bler[si, :, ai]).any():
                continue
            t0 = time.time()
            for mi, m in enumerate(cfg["mcs"]):
                zeros = 0
                for qi, q in enumerate(cfg["snr_db"]):
                    if zeros >= 2:
                        bler[si, qi, ai, mi] = 0.0
                        continue
                    b, n = point(v, q, spec, m, cfg)
                    bler[si, qi, ai, mi], nsl[si, qi, ai, mi] = b, n
                    zeros = zeros + 1 if b == 0 else 0
            np.savez(path, bler=bler, n_slots=nsl, tb_size=tbs, cfg=json.dumps(cfg_out, default=float))
            log(f"[{profile}] {v} km/h, DM-RS {spec}: {time.time() - t0:.0f} s")
    return path

def merge(base_path, extra_path, out_path):
    b, e = np.load(base_path), np.load(extra_path)
    cb, ce = json.loads(str(b["cfg"])), json.loads(str(e["cfg"]))
    for k in ("snr_db", "speeds_kmh", "mcs"):
        assert list(cb[k]) == list(ce[k]), k
    cfg = dict(cb)
    cfg["dmrs_specs"] = [[1, 1, a] for a in cb["dmrs_add_pos"]] + ce["dmrs_specs"]
    cfg["dmrs_add_pos"] = list(cb["dmrs_add_pos"]) + list(ce["dmrs_add_pos"])
    np.savez(out_path, bler=np.concatenate([b["bler"], e["bler"]], 2),
             tb_size=np.concatenate([b["tb_size"], e["tb_size"]], 0), cfg=json.dumps(cfg, default=float))
    return out_path
