# Datasets

Each dataset serves only the task its labels support. `python scripts/download_data.py` prints
sizes and licences, and asks before a large download.

| Dataset | Task | Label origin | Licence | Status in this repository |
| --- | --- | --- | --- | --- |
| [EuroSAT MS](https://zenodo.org/records/7711810) | Classification | Human, per patch | MIT, Copyright (c) 2023 Patrick Helber ([text](../data/examples/LICENSE)) | Downloaded, MD5 verified, used |
| [Dynamic World test tiles](https://zenodo.org/records/4766508) | Pseudo-label reliability | Expert consensus and model output | CC BY 4.0 | Downloaded, MD5 verified, used |
| [Dynamic World training tiles](https://doi.pangaea.de/10.1594/PANGAEA.933475) | Segmentation | Human, expert and non-expert | CC BY 4.0 | Not downloaded |
| [OSCD](https://ieee-dataport.org/open-access/oscd-onera-satellite-change-detection) | Change detection | Human, urban change | Page lists CC BY 4.0 and CC BY-NC-SA | Not downloaded |
| [LEVIR-CD](https://justchenhao.github.io/LEVIR/) | RGB building change | Human | Academic use only | Not downloaded |

Attribution for Dynamic World: National Geographic Society, Google and World Resources Institute.
Contains modified Copernicus Sentinel data.

## EuroSAT multispectral

- 27,000 GeoTIFF patches of 64 × 64 pixels, 13 bands, ten classes. All passed the checks on size,
  bands and coordinates.
- **Band order:** the files store B8A last. TerraScope reorders to B01…B08, B8A, B09…B12. Band means
  confirm it: the last band is the brightest near-infrared one, and band 11 is almost black.
- **Processing level:** Level-1C. B10, the cirrus band, is present and dark (mean 12). Level-2A
  products do not contain it.
- **Pixel size:** 9.92 to 10.08 m, stored per file.
- **Dates:** not in the files, so no temporal split is possible.
- **Spatial split `spatial_v1`:** patch centres go into 50 km blocks in EPSG:3035. Whole blocks are
  assigned to train, validation or test (60/20/20) while balancing classes. Training patches within
  5 km of a held-out patch are dropped (1,597 patches). Result: 14,817 train, 5,186 validation and
  5,400 test patches. Patch centres in different parts are at least 5.0 km apart on the map, 4.9 km on
  the ground. `data/splits/` holds the file and report.
- **Random split `random_v1`:** kept only to estimate optimism. In it, 40% of test patches touch a
  training patch and 91% have one within 5 km.

## Dynamic World test tiles

- 409 tiles of 512 × 512 pixels at 10 m, each with a two-band label file and nine probabilities.
- Band `lulc` is the expert consensus: 0 unmarked, 1 to 9 classes, 10 cloud. Band `label` is the
  model's top class, counted from 0. The argmax of the probabilities matches it on all but 2 of
  68 million pixels.
- `meta.csv` names the source scene of every tile, so the right scene can be requested. **The
  archive holds no imagery**, and pixel alignment with Sentinel-2 has not been verified.
- **Three tiles lie in the Kabylie region of Algeria**, from August 2019: two on the coast and one
  inland (36.70° N, 5.97° E). They are the only independent labels for Algeria found so far. None covers Tlemcen or Oran.

## Dynamic World training tiles

Put the PANGAEA archives in `data/raw/dynamic_world_train`. `scripts/export_dw_imagery.py --train N`
finds the table that links tiles to scenes, exports each scene from Earth Engine on the tile's own
grid, and keeps only tiles that pass the alignment test. The script detects column names, because
the archive could not be opened during development. Expect to adjust it if detection fails.

## OSCD

`python scripts/download_data.py oscd` uses links published by TorchGeo. They have not worked here: the
host was blocked. The link for the training labels is unverified and may point to the wrong host. If it fails, download the three
zips from IEEE DataPort with a free account. The official 14 training and 10 test cities are kept.
Three training cities, drawn with a fixed seed, become validation. Treat as non-commercial.

## LEVIR-CD

Download by hand and extract to `data/raw/levir_cd/{train,val,test}/{A,B,label}`. Results stay
separate from Sentinel-2: 0.5 m RGB from Texas is another sensor, scale and domain.

## Pretrained weights

| Weights | Licence | Use |
| --- | --- | --- |
| [SSL4EO-S12 ResNet18, 13 bands](https://huggingface.co/torchgeo/resnet18_sentinel2_all_moco) | CC BY 4.0 | Optional, `model.init=ssl4eo` |
| ImageNet, via torchvision | See torchvision | Optional, never in the RGB versus multispectral test |
| SegFormer and ChangeFormer | Non-commercial | Not used; both designs are written from the papers |

No pretrained weights were used in the results reported here.
