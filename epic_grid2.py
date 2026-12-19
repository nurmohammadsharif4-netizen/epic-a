
import os, json, time
import numpy as np
import torch
import epic_a as E

PROFILES = {"C300": dict(tdl_model="C", delay_spread=300e-9), "D30": dict(tdl_model="D", delay_spread=30e-9)}
CFG2 = dict(E.CFG)
CFG2.update(mcs=list(range(3, 28, 2)), min_slots=256, max_slots=4096, target_errors=100,
            batch=256, refine_low=0.001, refine_high=0.5)

def point(speed, snr, a, m, cfg):
    n_err, n = 0, 0
    while True:
        b = E.simulate_point(speed, snr, a, m, cfg["batch"], cfg["batch"], cfg)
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
