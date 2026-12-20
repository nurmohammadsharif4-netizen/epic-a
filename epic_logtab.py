"""EPIC-A review: BLER tables interpolated in log-BLER instead of BLER.

LogTables is epic_a2.Tables with one change: between the grid SNRs (2.5 dB apart) the BLER is
interpolated linearly in log(BLER), which follows the waterfall, where log-BLER is close to linear
in SNR. A grid entry of 0 (no error in the slots simulated there) is treated as FLOOR, so a point
next to it is not pulled to zero; this keeps the tables on the cautious side below about 1e-3.
Everything else (fine SNR step, the copy smoothed by the SNR-report error) is as in Tables.
"""
import numpy as np
from epic_a2 import Tables, FINE_STEP

FLOOR = 1e-4


class LogTables(Tables):
    def __init__(self, grid_path, snr_report_std=1.0, floor=FLOOR):
        super().__init__(grid_path, snr_report_std)
        coarse = np.array(self.cfg["snr_db"])
        lb = np.log(np.clip(np.load(grid_path)["bler"], floor, 1.0))   # [S, Q, A, M]
        fine = np.empty_like(self.true)
        for s in range(self.S):
            for a in range(self.A):
                for m in range(self.M):
                    fine[s, :, a, m] = np.exp(np.interp(self.snr, coarse, lb[s, :, a, m]))
        self.true = np.clip(fine, 0.0, 1.0)
        if snr_report_std > 0:                        # same smoothing as Tables, on the new curve
            k = np.arange(-4 * snr_report_std, 4 * snr_report_std + 1e-9, FINE_STEP)
            w = np.exp(-0.5 * (k / snr_report_std) ** 2); w /= w.sum()
            pad = len(k) // 2
            padded = np.concatenate([np.repeat(self.true[:, :1], pad, 1), self.true,
                                     np.repeat(self.true[:, -1:], pad, 1)], axis=1)
            self.rep = np.zeros_like(self.true)
            for i, wi in enumerate(w):
                self.rep += wi * padded[:, i:i + len(self.snr)]
        else:
            self.rep = self.true.copy()
