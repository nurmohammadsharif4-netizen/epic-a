"""EPIC-A: BLER grid for a 2-layer uplink (2 UE antennas, 4 BS antennas), stage 4b format."""
import os, json, time
import numpy as np
import torch
import sionna.phy as sp
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter, PUSCHReceiver
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.channel import OFDMChannel
import epic_grid2 as G2

_links = {}


def link(add_pos, mcs, cfg):
    L = cfg["num_layers"]
    key = (add_pos, mcs, L)
    if key not in _links:
        c = PUSCHConfig()
        c.carrier.subcarrier_spacing = cfg["scs_khz"]
        c.carrier.n_size_grid = cfg["n_prb"]
        c.num_antenna_ports = L
        c.num_layers = L
        c.precoding = "codebook" if L > 1 else "non-codebook"
        if L > 1:
            c.tpmi = 0
        c.dmrs.additional_position = add_pos
        c.dmrs.dmrs_port_set = list(range(L))
        c.tb.mcs_index = mcs
        tx = PUSCHTransmitter(c)
        rx = PUSCHReceiver(tx, return_tb_crc_status=True)
        _links[key] = (tx, rx, int(tx._tb_size))
    return _links[key]


def simulate_point(speed_kmh, snr_db, add_pos, mcs, n_slots, batch, cfg):
    tx, rx, _ = link(add_pos, mcs, cfg)
    v = speed_kmh / 3.6
    tdl = TDL(cfg["tdl_model"], delay_spread=cfg["delay_spread"], carrier_frequency=cfg["carrier_frequency"],
              min_speed=v, max_speed=v, num_rx_ant=cfg["num_rx_ant"], num_tx_ant=cfg["num_layers"])
    ch = OFDMChannel(tdl, tx.resource_grid, normalize_channel=True)
    no = torch.tensor(10 ** (-snr_db / 10), device=sp.config.device)
    errs, n = 0, 0
    with torch.no_grad():
        while n < n_slots:
            x, _ = tx(batch)
            _, crc = rx(ch(x, no), no)
            errs += int((~crc).sum()); n += crc.numel()
    return errs / n


def point(speed, snr, a, m, cfg):
    n_err, n = 0, 0
    while True:
        b = simulate_point(speed, snr, a, m, cfg["batch"], cfg["batch"], cfg)
        n_err += round(b * cfg["batch"]); n += cfg["batch"]
        if n < cfg["min_slots"]:
            continue
        bler = n_err / n
        if not (cfg["refine_low"] <= bler <= cfg["refine_high"]) and n_err > 0:
            return bler, n
        if n_err == 0 and n >= cfg["min_slots"]:
            return 0.0, n
        if n_err >= cfg["target_errors"] or n >= cfg["max_slots"]:
            return bler, n


def grid(out_dir, profile="D30", num_layers=2, log=print):
    cfg = dict(G2.CFG2); cfg.update(G2.PROFILES[profile]); cfg["num_layers"] = num_layers
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"bler_grid_{profile}_{num_layers}L.npz")
    S, Q, A, M = (len(cfg[k]) for k in ("speeds_kmh", "snr_db", "dmrs_add_pos", "mcs"))
    if os.path.exists(path):
        d = np.load(path); bler, nsl = d["bler"], d["n_slots"]
    else:
        bler, nsl = np.full((S, Q, A, M), np.nan), np.zeros((S, Q, A, M))
    tbs = np.array([[link(a, m, cfg)[2] for m in cfg["mcs"]] for a in cfg["dmrs_add_pos"]])
    for si, v in enumerate(cfg["speeds_kmh"]):
        for ai, a in enumerate(cfg["dmrs_add_pos"]):
            if not np.isnan(bler[si, :, ai]).any():
                continue
            t0 = time.time()
            for mi, m in enumerate(cfg["mcs"]):
                zeros = 0
                for qi, q in enumerate(cfg["snr_db"]):
                    if zeros >= 2:
                        bler[si, qi, ai, mi] = 0.0
                        continue
                    b, n = point(v, q, a, m, cfg)
                    bler[si, qi, ai, mi], nsl[si, qi, ai, mi] = b, n
                    zeros = zeros + 1 if b == 0 else 0
            np.savez(path, bler=bler, n_slots=nsl, tb_size=tbs,
                     cfg=json.dumps({k: v for k, v in cfg.items()}, default=float))
            log(f"[{profile}, {num_layers} layers] {v} km/h, {a} additional DM-RS: {time.time() - t0:.0f} s")
    return path
