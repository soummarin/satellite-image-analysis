# Setup

Python 3.11 or newer and Node 22.22 or newer are needed. `requirements.txt` lists the exact versions tested on
Linux with Python 3.13. `pyproject.toml` holds the wider ranges used on other machines.

## macOS (MacBook Air M2)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[api,notebooks,dev,earthengine]"
python -c "import torch; print(torch.backends.mps.is_available())"   # expect True
sysctl -n hw.memsize && df -h .                                      # check memory and disk first
```

EuroSAT needs about 8 GB of free disk: 2.1 GB zipped, 2.9 GB extracted and 2.9 GB packed. Training
picks MPS by itself. If an operation is missing on MPS, set `PYTORCH_ENABLE_MPS_FALLBACK=1`. MPS has
not been tested yet; CPU has.

## CPU only

The same install works. `configs/experiments_cpu.yaml` is the matrix that was run on two cores.

## Kaggle (T4)

This notebook has never been executed. Open `kaggle/terrascope_kaggle.ipynb` in a new Kaggle notebook. Set the accelerator to T4 and turn
internet on. Save each session's output and attach it to the next one: finished runs are skipped and
an interrupted run continues from its last epoch.

## Earth Engine

Needed for segmentation imagery and the Algerian case studies.

1. Register a Cloud project for non-commercial use at <https://earthengine.google.com>.
2. Run `earthengine authenticate` and sign in yourself in the browser.
3. Copy `.env.example` to `.env`, then `export EE_PROJECT=your-project-id`.
4. Test the image-to-mask match before training anything:
   `python scripts/export_dw_imagery.py --check 20`

The command exits with an error if fewer than 90% of testable tiles align.

## Run the application

```bash
uvicorn app.main:app --app-dir backend --port 8000     # terminal 1
cd frontend && npm ci && npm run dev                   # terminal 2, http://localhost:5173
```

`docker compose up --build` is provided too. It has not been tested, because no Docker daemon was
available during development.
