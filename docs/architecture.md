# Architecture

One installable package, `terrascope`, holds all logic. Scripts, notebooks and the API import it, so
a number cannot differ between them.

## System

```mermaid
flowchart TB
  subgraph Sources
    E[EuroSAT] ; D[Dynamic World] ; O[OSCD and LEVIR-CD] ; S[Sentinel-2 L1C]
  end
  Sources --> P["Data layer: band order, reflectance, grids, spatial splits"]
  P --> T["Training engine: one loop for three tasks"]
  T --> R[("Registry: config, metrics, per-place results")]
  T --> M[("Checkpoints with band list and statistics")]
  R --> A["Studies: intervals, uncertainty, clouds"]
  A --> N[Notebooks and report]
  R --> B[FastAPI]
  M --> B
  B --> W[React dashboard]
```

## Data pipeline

```mermaid
flowchart LR
  A[Download] --> B{MD5 matches?}
  B -- no --> X[Stop]
  B -- yes --> C[Check size, bands, coordinates]
  C --> D[Reorder bands]
  D --> E[Assign 50 km blocks]
  E --> F[Drop training patches within 5 km of held-out ones]
  F --> G[Leakage report]
```

## Classification

```mermaid
flowchart LR
  A[13-band patch] --> B{RGB or 10 bands} --> C[Standardise] --> D[CNN, ResNet18 or EfficientNet-B0]
  D --> E[Probabilities] --> F[Entropy and ensemble disagreement]
  D --> G[Grad-CAM]
```

## Segmentation (implemented, not trained on real data)

```mermaid
flowchart LR
  A[Human mask with scene ID] --> B[Export the same scene on the same grid]
  B --> C{Shift test: best match at zero?}
  C -- no --> X[Reject tile]
  C -- yes --> D[U-Net, DeepLabV3+ or SegFormer-B0]
  D --> E[Class map] --> F[Areas, GeoTIFF, polygons]
```

## Change detection (implemented, not trained on real data)

```mermaid
flowchart LR
  A[Before] --> C{Same grid, bands and units?}
  B[After] --> C
  C -- no --> X[Refuse and say why]
  C -- yes --> D[Shared encoder on both dates]
  D --> E[Feature difference] --> F[Decoder] --> G[Change probability]
  G --> H[Mask, regions, areas]
```

## Decisions

- **No database.** Runs, uploads and analyses are JSON and raster files. One user on one machine
  needs no more.
- **One training loop** for three tasks. They differ in data, metric and loss weights only.
- **Deterministic run IDs.** The ID ends in a hash of the configuration. The same configuration is
  never trained twice, and an interrupted one resumes.
- **Training never sees the test split.** `test()` stores the score with a timestamp and returns the
  stored score afterwards. The uncertainty and cloud studies reuse the test patches.
- **Checkpoints describe themselves:** bands, statistics, resolution and processing level. The API
  refuses an image that does not fit instead of guessing.
- **Ground area is geodesic** for every coordinate system. It is tested against the closed-form area
  of an Algerian map cell to 0.5%, in four projections.
