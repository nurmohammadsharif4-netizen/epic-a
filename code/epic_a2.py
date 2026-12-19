"""EPIC-A: BLER tables and the pair-selection rule."""
import json
import numpy as np

FINE_STEP = 0.1  # dB


class Tables:
    """BLER tables on a fine SNR grid, plus a copy smoothed by the SNR-report error."""

    def __init__(self, grid_path, snr_report_std=1.0):
        d = np.load(grid_path)
        self.cfg = json.loads(str(d["cfg"]))
        coarse = np.array(self.cfg["snr_db"])
        bler = d["bler"]                                     # [S, Q, A, M]
        if np.isnan(bler).any():
            raise ValueError("Grid has unfinished speeds; finish stage 1 first.")
        self.tbs = d["tb_size"].astype(float)                # [A, M]
        self.dmrs_sym = np.array(self.cfg["dmrs_add_pos"]) + 1
        self.snr = np.arange(coarse[0], coarse[-1] + 1e-9, FINE_STEP)
        S, _, A, M = bler.shape
        self.S, self.A, self.M = S, A, M
        fine = np.empty((S, len(self.snr), A, M))
        for s in range(S):
            for a in range(A):
                for m in range(M):
                    fine[s, :, a, m] = np.interp(self.snr, coarse, bler[s, :, a, m])
        self.true = np.clip(fine, 0.0, 1.0)
        if snr_report_std > 0:
            k = np.arange(-4 * snr_report_std, 4 * snr_report_std + 1e-9, FINE_STEP)
            w = np.exp(-0.5 * (k / snr_report_std) ** 2)
            w /= w.sum()
            pad = len(k) // 2
            padded = np.concatenate([np.repeat(self.true[:, :1], pad, 1), self.true,
                                     np.repeat(self.true[:, -1:], pad, 1)], axis=1)
            self.rep = np.zeros_like(self.true)
            for i, wi in enumerate(w):
                self.rep += wi * padded[:, i:i + len(self.snr)]
        else:
            self.rep = self.true.copy()

    def idx(self, snr_db):
        return np.clip(np.rint((snr_db - self.snr[0]) / FINE_STEP), 0, len(self.snr) - 1).astype(int)


def guess_confusion(S, p_wrong):
    """P(guess = j | true = i): right with prob 1-p, else a neighbouring group."""
    C = np.zeros((S, S))
    for i in range(S):
        nb = [j for j in (i - 1, i + 1) if 0 <= j < S]
        C[i, i] = 1 - p_wrong
        for j in nb:
            C[i, j] = p_wrong / len(nb)
    return C


def _select(risk, lam, tbs):
    """Highest-TB pair with risk <= lam; if none, the lowest-risk pair."""
    U, A, M = risk.shape
    ok = risk <= lam[:, None, None]
    score = np.where(ok, tbs[None], -1.0).reshape(U, -1)
    best = score.argmax(1)
    none = score.max(1) < 0
    best[none] = risk.reshape(U, -1)[none].argmin(1)
    return best // M, best % M
