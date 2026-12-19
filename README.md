# EPIC-A: Joint DM-RS and MCS Selection with Per-Group BLER Guarantees from HARQ Feedback for 5G NR Uplink

Code and results for the paper by Md. Nurmohammad Sharif and Md. Yeakub Ali (RUET).

- `code/`: simulator and methods (EPIC-A, OLLA, SALAD, joint Thompson sampling), checkpoint helper.
- Repository root: modules added in the revision: `epic_dec.py` (decoded closed loop), `epic_dm2.py` (double-symbol and type-2 DM-RS), `epic_harq.py` and `epic_ml.py` (HARQ combining, MIMO), `epic_nv.py` (NVIDIA SALAD comparison), plus updated `epic_a.py` and `epic_grid2.py`.
- `results/`: all result tables (CSV) and certified settings (`stage5a/certified.json`).
  - `part7_salad_check/`: SALAD vs the NVIDIA implementation
  - `part8_mimo/`, `part8_mimo_harq/`: MIMO and HARQ-combining results
  - `part9_decoded/`: closed loop with every slot decoded
  - `part10_review/`: DCI switching, extra DM-RS settings, sensitivity
- `bler_grids/`: Sionna 5G NR PUSCH BLER tables (TDL-C 300 ns, TDL-D 30 ns).
- `figures/`: paper figures.

Datasets are not redistributed. Get them from their official sources:
DeepMIMO (deepmimo.net), WAIR-D (arXiv:2212.02159), Berlin V2X (IEEE DataPort).
