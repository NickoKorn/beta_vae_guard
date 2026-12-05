# Beta Guard VAE

Closed-loop ControlVAE-PI training for `Varix` (AUTOENCODIX) with Lucas $(\epsilon, \delta)$-collapse detection and ring-buffer rollback.

## Struktur

- [`configs/`](configs/) – Experiment-Konfigurationen (`guarded_varix.json`, `guarded_varix_eps0_1.json`)
- [`src/core_real_final/`](src/core_real_final/) – Trainer, ControlVAE-PI-Scheduler, Datenloader & CLI
- [`src/analysis/`](src/analysis/) – Latent-Space- & Geometrie-/Topologie-Analysen (`latent.py`)
- [`tests/`](tests/) – Unit- & Regressionstests
- [`windows/`](windows/) – PowerShell-Startskripte & Windows-Requirements (RTX 5090 / CUDA 12.8)
- [`notebooks/`](notebooks/) – Reproduzierbare Thesis-Notebooks (alle Plots inline), u. a.:
  - `08_tcga_3pillars_network_tda_zadu.ipynb` – Diskrete Cluster (TCGA): Network Science (`Modularity Q`) + `TDA` + `ZADU`
  - `09_paul15_trajectory_zadu_network_tda.ipynb` – Kontinuierliche Y-Gabelung (`Paul15`): `ZADU` + Network + `TDA`
  - `12_fucci_cellcycle_gudhi_h1_zadu.ipynb` – Biologischer Zellzyklus (`FUCCI U2OS`): $H_1$-Persistenz & `ZADU`
  - `13_unified_s1_ring_vs_fucci_h1_zadu.ipynb` – Labor ($S^1$-Ring) vs. Realität (`FUCCI`): 70-Varianten-$H_1$-Studie & Live `ZADU + TDA` UND-Gate Guard + `ControlVAE-PI`

## Starten (Linux)

Umgebung einrichten (`uv`):
```bash
uv sync
```

Einzellauf (TCGA oder GUDHI):
```bash
.venv/bin/python -m src.core_real_final.main /pfad/zum/output --dataset tcga --group ontix_standard --variant base
.venv/bin/python -m src.core_real_final.main /pfad/zum/output --dataset gudhi --topology circle --ki 0.6
```

Komplettes Raster anzeigen oder starten:
```bash
.venv/bin/python -m src.core_real_final.main --list-grid --dataset tcga
.venv/bin/python -m src.core_real_final.main /pfad/zum/output --dataset tcga --grid
```

TCGA-Baselines (`freeze`, `early_stop`, `controlvae`) + GUDHI-Suite:
```bash
.venv/bin/python -m src.core_real_final.run_5090_experiments /pfad/zum/output --suite all --workers 2
```