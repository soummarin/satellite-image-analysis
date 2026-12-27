# TerraScope: Satellite Intelligence

A research framework for reading land cover from multispectral Sentinel-2 images. **Classification is
trained and tested on real data.** Semantic segmentation and change detection are implemented as
software but have not been trained on real data, so no performance is claimed for them.

![Classification page](docs/images/classification.png)

## Demo

![Demo of the main pages](docs/demo/demo.gif)

Recorded from the local app: two real EuroSAT test patches, classified by the small CNN shipped in this repository. Waiting time is cut.

## What is finished and what is planned

| Part | State | Evidence |
| --- | --- | --- |
| Classification, reduced budget | **Completed** on real data | 23 stored runs |
| Uncertainty on clear images | **Completed** on real data | Stored summary, notebook 07 |
| Dynamic World predictions against experts | **Completed** on real data | 409 tiles, notebook 04 |
| Cloud robustness | **Simulation only** | Notebook 07 |
| Application | **Working** for classification | API and dashboard tests |
| Segmentation models | Code only, **not trained on real data** | Tests on generated scenes |
| Change-detection models | Code only, **not trained on real data** | Tests on generated scenes |
| Full 77-run study, Kaggle, Tlemcen and Oran | **Planned** | [Limitations](docs/limitations.md) |

## Research question

How effectively can deep learning read land cover and environmental change from multispectral
satellite images, and how reliable are its answers across places, seasons and atmospheres?

Most published scores leave two things unclear: whether neighbouring patches leaked from training
into test, and whether compared models started equal. The classification study here controls both.

## Results

<!-- results:start -->
**Reduced budget, on a CPU:** 4,000 training patches, 6 epochs, tested on 5,400 patches in 256 map blocks.

| Model | Input | Macro F1 | Accuracy | Seeds | Parameters |
| --- | --- | --- | --- | --- | --- |
| Small CNN | 10 bands | 0.882 ± 0.009 | 0.887 ± 0.008 | 3 | 0.4 M |
| ResNet18 | 10 bands | 0.860 ± 0.005 | 0.864 ± 0.006 | 3 | 11.2 M |
| EfficientNet-B0 | 10 bands | 0.806 ± 0.003 | 0.811 ± 0.003 | 3 | 4.0 M |
| Small CNN | RGB | 0.767 ± 0.004 | 0.774 ± 0.005 | 3 | 0.4 M |
| ResNet18 | RGB | 0.745 ± 0.007 | 0.754 ± 0.007 | 3 | 11.2 M |
| EfficientNet-B0 | RGB | 0.657 ± 0.009 | 0.666 ± 0.008 | 3 | 4.0 M |
<!-- results:end -->

- **Extra bands help.** Ten bands beat RGB by 11.5 to 14.9 points of macro F1 for all three
  architectures. The lowest 95% interval bound is 8.6 points.
- **Random splits are optimistic.** ResNet18 scores 4.7 points higher with a random split, but the two
  splits have different test sets. On the 1,094 test patches they share, the gap is 2.5 points (95%
  interval 0.4 to 4.7).
- **Ensemble uncertainty finds errors on clear images.** Keeping the most certain 80% of answers from
  five ResNet18 networks cuts errors from 12.4% to 4.8%.
- **Single networks become confidently wrong under simulated cloud.** With 40% of every patch covered,
  a single ResNet18 is wrong with over 90% probability on 53% of patches (mean of three seeds). The
  ensemble was not tested under cloud, and real cloud was not tested at all.
- **Free labels have a price.** Published Dynamic World predictions match experts on 73.8% of pixels. Keeping
  only confident ones removes nearly all shrub, grass and flooded vegetation.

Full tables: [docs/results.md](docs/results.md). Discussion: [research report](docs/research_report.md).

## What it does

- Compares three classifiers on RGB and ten-band input, with spatial splits and block bootstrap
  intervals.
- Measures uncertainty with Monte Carlo dropout, deep ensembles and temperature scaling.
- Includes a content-based test of image-to-mask alignment. It has run on generated data only.
- Computes ground area on the ellipsoid, checked to 0.5% against a known cell in four projections.
  This is area arithmetic, not a test of model accuracy in any region.
- Exports GeoTIFF, GeoJSON, CSV and HTML reports.
- Refuses images with missing bands, the wrong resolution or no reflectance, and says why.

| | |
| --- | --- |
| ![Laboratory](docs/images/laboratory.png) | ![Overview](docs/images/overview.png) |

## Install

```bash
git clone <your repository URL> satellite-image-analysis && cd satellite-image-analysis
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[api,notebooks,dev]"
```

[Setup for Mac M2, Kaggle and Earth Engine](docs/setup.md)

## Run the application

```bash
uvicorn app.main:app --app-dir backend --port 8000
cd frontend && npm ci && npm run dev      # http://localhost:5173
```

One small trained classifier (1.6 MB) and ten real test patches ship with the repository, so
classification works from a fresh clone. API reference: <http://localhost:8000/docs>.

## Reproduce the experiments

```bash
python scripts/download_data.py eurosat_ms dynamic_world_test   # 6 GB, asks first
python scripts/prepare_data.py eurosat_ms
python scripts/run_matrix.py configs/experiments_cpu.yaml       # the runs reported here
python scripts/analyse.py                                       # studies whose inputs exist
python scripts/generate_report.py
python scripts/run_notebooks.py
```

`analyse.py --out DIR` writes elsewhere and leaves the stored summaries alone.

The full study is `configs/experiments.yaml` (77 runs, 60 GPU-hour budget). **It has not been run.**
Time it first with `--benchmark`. `kaggle/terrascope_kaggle.ipynb` is prepared but has never been
executed.

Train one model: `python scripts/train.py configs/classification.yaml --set seed=1 bands=rgb --test`

## Test

```bash
pytest                                    # Python and API, including real inference
cd frontend && npm test && npm run build
```

Segmentation and change tests train small models on generated scenes. They prove that the pipeline
works, not that a model is good. Frontend tests replace the server with fixed replies.

## Methods

| Topic | Read |
| --- | --- |
| Splits, statistics, uncertainty | [methodology.md](docs/methodology.md) |
| Dataset sources, licences, limits | [datasets.md](docs/datasets.md) |
| Architecture and workflow diagrams | [architecture.md](docs/architecture.md) |
| Limitations and unverified parts | [limitations.md](docs/limitations.md) |
| Ten executed notebooks | [notebooks/](notebooks/) |

**Trained on real data:** small CNN, ResNet18, EfficientNet-B0. **Implemented only:** U-Net,
DeepLabV3+, SegFormer-B0, Siamese U-Net and a compact transformer inspired by ChangeFormer. The
change-vector baseline exists as functions, but is not yet part of the experiment runner.

## Future work

1. Connect Earth Engine, pass the 20-tile alignment check and train segmentation.
2. Connect the differencing baseline to the experiment runner, download OSCD, and compare learned detectors with differencing on ten unseen cities.
3. Repeat classification with the full budget and with Sentinel-2 pretraining.
4. Describe Tlemcen and Oran, then label reference points with the written protocol.

## Licence

Code: MIT. Datasets keep their own licences. The example patches in `data/examples` come from EuroSAT:
MIT, Copyright (c) 2023 Patrick Helber, [full text](data/examples/LICENSE) and
[attribution](data/examples/README.md). OSCD and LEVIR-CD restrict commercial use and are not
included. Contains modified Copernicus Sentinel data. Dynamic World labels: National Geographic Society, Google and
World Resources Institute, CC BY 4.0.
