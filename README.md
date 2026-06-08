# Diploma project repository

This repository contains the diploma report and three neural-network implementations for 2D blood-flow / Navier-Stokes modelling in straight or stenosed vessels.

## Contents

```text
.
├── diploma_report.pdf
├── PhyGeoNet/
├── PINN/
└── Supervised parametrised PINN/
```

## Projects

### `PhyGeoNet/`

Flux-corrected supervised PhyGeoNet conversion from the original notebook.

Main files:

```text
configs.yaml
models.py
training.py
prediction.py
predictions/
```

Run:

```bash
python training.py --config configs.yaml
python prediction.py --config configs.yaml
```

Main outputs are saved in `PhyGeoNet/predictions/`, including the trained checkpoint, training log, mesh/CFD-profile plots, predicted fields, flux diagnostics, and velocity/pressure contour plots.

---

### `PINN/`

Physics-Informed Neural Network for 2D Navier-Stokes flow. It supports transient and steady cases, straight or stenosed geometry, training-point sampling, prediction, evaluation, and tests.

Main files/folders:

```text
configs.yaml
core/
data/
experiment_2/
prediction/
test/
requirements.txt
```

Run:

```bash
pip install -r requirements.txt
python -m core.train
python -m core.main
```

Optional:

```bash
python -m core.data_sampling
pytest test
```

Main outputs are saved in `PINN/prediction/`, `PINN/data/training data/`, `PINN/data/eval data/`, and saved experiment folders such as `PINN/experiment_2/`.

---

### `Supervised parametrised PINN/`

Parametrized supervised model with added steady incompressible Navier-Stokes physics-informed losses. The model predicts `u`, `v`, and `p` from `(x, y, s)`, where `s` is stenosis severity.

Main files:

```text
configs.yaml
models.py
training.py
prediction.py
requirements.txt
predictions/
```

Run:

```bash
pip install -r requirements.txt
python training.py --config configs.yaml
python prediction.py --config configs.yaml
```

Main outputs are saved in `Supervised parametrised PINN/predictions/`, including checkpoint, loss history, metrics, prediction grid, contour plots, profile comparisons, and flux diagnostics.

## Notes

- `predictions/`, `prediction/`, `experiment_2/`, and `data/` contain saved outputs from previous runs.
- The main editable configuration files are the `configs.yaml` files inside each project folder.
- Python cache folders such as `__pycache__/` are not required for running the projects.
