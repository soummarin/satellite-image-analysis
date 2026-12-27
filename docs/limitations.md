# Limitations and unverified parts

No independent review of this work has been recorded yet.

## Not done

| Part | State | What is missing |
| --- | --- | --- |
| Segmentation models | Code tested on generated scenes | Earth Engine access and a GPU |
| Change-detection models | Code tested on generated scenes | OSCD download and a GPU |
| Differencing baseline | Functions exist, never called by the experiment runner, no tests | Code to run it on validation and test cities |
| Summaries for segmentation and change | Not written; `analyse.py` covers classification and Dynamic World | Code |
| OSCD training labels | Link unverified; TorchGeo lists another host for this file, and two checksums are missing | Correct link and checksums |
| LEVIR-CD benchmark | Code tested on a miniature copy of its layout | Manual download and a GPU |
| Full 77-run matrix | 23 reduced runs done instead | A GPU |
| Pretrained comparison | Loader tested | Weights host was blocked |
| Tlemcen and Oran | Export script written | Earth Engine access; scene availability unverified |
| Alignment check on 20 tiles | Test method verified on generated data | Earth Engine access |
| Natural cloud and season studies | Planned, no code | Data and code |
| Dynamic World training tiles | Reader written without seeing the files | Download from PANGAEA |
| Apple MPS and CUDA | Supported in code | Never run on either |
| Docker images | Written | No Docker daemon to build them |
| Kaggle notebook | Written | Never executed |

## Results that exist

- **Reduced training.** Classifiers saw 4,000 patches for six epochs. Rankings between
  architectures can change with a full budget, because larger networks need more data and time.
- **Europe only.** EuroSAT scores say nothing about Algeria. No model trained here was evaluated there.
- **Random against spatial split.** The 4.7-point difference compares two test sets. On shared patches
  it is 2.5 points (95% interval 0.4 to 4.7).
- **Distance between splits** is measured between patch centres on a map. The smallest is 4.9 km on the
  ground.
- **One learning rate** was used for all inputs and architectures. None was tuned separately.
- **Reused test patches.** Training never used them, but the uncertainty and cloud studies did reuse
  the classification test set.
- **Patch labels.** The classifier names a 640 m square. It is not a map with 10 m detail.
- **Training time.** Runs shared two CPU cores with other work, so stored durations are not a fair
  speed comparison. `experiments/summaries/speed.json` holds a separate benchmark.
- **Simulated cloud** covers brightness and occlusion only, with the same cover in every patch. Only
  single networks were tested under it, not the ensemble.
- **Provenance.** Runs store a commit but not whether files had uncommitted changes. One run (ResNet18,
  ten bands, seed 0) was interrupted and resumed.
- **Dynamic World consensus** excludes pixels where experts were unsure, which flatters any model.
- **Level-1C** keeps atmospheric effects. The models should not be used on Level-2A.
