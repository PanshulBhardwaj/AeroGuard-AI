<<<<<<< HEAD
# AeroGuard AI

Edge-optimized aircraft engine failure prediction and RUL estimation on NASA C-MAPSS.
Research/educational prototype - not an aviation-certified safety system.

## Status
Phase 1 (environment + dataset ingestion) is included. Later phases will be added to this repo.

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_data.py
python scripts/phase1_check.py
pytest -q
```
Dataset: https://www.kaggle.com/datasets/behrad3d/nasa-cmaps (extract anywhere inside `data/raw/`).
=======
# AeroGuard-AI
AeroGuard 
>>>>>>> c869cdac1b60c70940c49fa59dd94abb4037ca3a
