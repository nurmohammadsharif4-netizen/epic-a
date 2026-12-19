
import os, json, time
import numpy as np
import torch
import sionna.phy as sp
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter, PUSCHReceiver
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.channel import OFDMChannel

CFG = dict(carrier_frequency=3.5e9, scs_khz=30, n_prb=24, num_rx_ant=4, tdl_model="C",
           delay_spread=300e-9, speeds_kmh=[3, 60, 120, 350], snr_db=list(np.arange(-5.0, 30.1, 2.5)),
           dmrs_add_pos=[0, 1, 2, 3], mcs=[3, 5, 9, 13, 16, 19, 22, 25, 27],
           slots_per_point=256, batch=128, alpha=0.10)

def setup(seed=1, device=None):
    avail = list(sp.config.available_devices)
    if device is None:
        gpus = [d for d in avail if str(d).startswith("cuda")]
        device = gpus[0] if gpus else "cpu"
    elif device == "cuda":
        device = "cuda:0"
    if device not in avail:
        raise ValueError(f"Device {device} not in Sionna's list {avail}")
    sp.config.device = device
    sp.config.seed = seed
    return device

_links = {}

def link(add_pos, mcs, cfg=CFG):
    key = (add_pos, mcs)
    if key not in _links:
        c = PUSCHConfig()
        c.carrier.subcarrier_spacing = cfg["scs_khz"]
        c.carrier.n_size_grid = cfg["n_prb"]
        c.dmrs.additional_position = add_pos
        c.tb.mcs_index = mcs
        tx = PUSCHTransmitter(c)
        rx = PUSCHReceiver(tx, return_tb_crc_status=True)
        _links[key] = (tx, rx, int(tx._tb_size))
    return _links[key]

def tb_size(add_pos, mcs):
    return link(add_pos, mcs)[2]

def simulate_point(speed_kmh, snr_db, add_pos, mcs, n_slots, batch, cfg=CFG):
    tx, rx, _ = link(add_pos, mcs, cfg)
    v = speed_kmh / 3.6
    tdl = TDL(cfg["tdl_model"], delay_spread=cfg["delay_spread"], carrier_frequency=cfg["carrier_frequency"],
              min_speed=v, max_speed=v, num_rx_ant=cfg["num_rx_ant"])
    ch = OFDMChannel(tdl, tx.resource_grid, normalize_channel=True)
    no = torch.tensor(10 ** (-snr_db / 10), device=sp.config.device)
    errs, n = 0, 0
    with torch.no_grad():
        while n < n_slots:
            x, _ = tx(batch)
            y = ch(x, no)
            _, crc = rx(y, no)
            errs += int((~crc).sum())
            n += crc.numel()
    return errs / n
