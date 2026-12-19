"""EPIC-A review: closed-loop comparison with every outcome decoded by the full Sionna PUSCH chain."""
import inspect
import numpy as np
import torch
import sionna.phy as sp
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.channel import OFDMChannel
import epic_a as L
import epic_grid2 as G2
import epic_rev as R

_src = inspect.getsource(R.run)
_edits = [
    ("session_log=False, diag=False):", "session_log=False, diag=False, decoder=None):"),
    ("g_err=np.zeros(S), g_n=np.zeros(S),", "g_err=np.zeros(S), g_n=np.zeros(S), g_pred=np.zeros(S),"),
    ("            fail = (u_draw < p_fail).astype(float)\n",
     "            fail = (u_draw < p_fail).astype(float) if decoder is None else decoder(true_g, snr, a, m)\n"
     "            np.add.at(st[\"g_pred\"], true_g, p_fail)\n"),
    ('n=st["g_n"][gi], err=st["g_err"][gi]))',
     'n=st["g_n"][gi], err=st["g_err"][gi], predicted_bler=st["g_pred"][gi] / max(st["g_n"][gi], 1)))'),
    ('n=n, err=st["g_err"].sum(),', 'n=n, err=st["g_err"].sum(), predicted_bler=st["g_pred"].sum() / n,'),
]
for _a, _b in _edits:
    assert _src.count(_a) == 1, _a
    _src = _src.replace(_a, _b)
_ns = dict(vars(R))
exec(compile(_src, R.__file__ + " (decoded)", "exec"), _ns)
run = _ns["run"]


class Decoder:
    """Decodes one slot for many users at once: one Sionna call per (speed, DM-RS, MCS) in the slot."""

    def __init__(self, T, profile):
        self.cfg = dict(G2.CFG2); self.cfg.update(G2.PROFILES[profile])
        self.speeds = np.array(T.cfg["speeds_kmh"], float)
        self.add_pos, self.mcs = list(T.cfg["dmrs_add_pos"]), list(T.cfg["mcs"])
        self._ch, self.slots = {}, 0

    def channel(self, g, a, rg):
        if (g, a) not in self._ch:
            v = self.speeds[g] / 3.6
            tdl = TDL(self.cfg["tdl_model"], delay_spread=self.cfg["delay_spread"],
                      carrier_frequency=self.cfg["carrier_frequency"], min_speed=v, max_speed=v,
                      num_rx_ant=self.cfg["num_rx_ant"])
            self._ch[(g, a)] = OFDMChannel(tdl, rg, normalize_channel=True)
        return self._ch[(g, a)]

    def __call__(self, g, snr, a, m):
        fail = np.zeros(len(g))
        key = (g * 64 + a) * 64 + m
        with torch.no_grad():
            for k in np.unique(key):
                idx = np.where(key == k)[0]
                gi, ai, mi = int(g[idx[0]]), int(a[idx[0]]), int(m[idx[0]])
                tx, rx, _ = L.link(self.add_pos[ai], self.mcs[mi], self.cfg)
                no = torch.tensor(10 ** (-snr[idx] / 10), dtype=torch.float32, device=sp.config.device)
                x, _ = tx(len(idx))
                y = self.channel(gi, ai, tx.resource_grid)(x, no.view(-1, 1, 1, 1, 1))
                _, crc = rx(y, no.view(-1, 1, 1))
                fail[idx] = (~crc.reshape(-1)).cpu().numpy().astype(float)
        self.slots += len(g)
        return fail
