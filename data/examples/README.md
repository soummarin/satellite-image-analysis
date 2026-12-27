# Example patches

Ten Sentinel-2 patches from EuroSAT multispectral, one per class. Each is the first test file of its
class by name, so none was picked for looking good. They belong to the spatial test split, so no model offered by the
application was trained on them.

**Source.** Helber, Bischke, Dengel and Borth, [EuroSAT](https://zenodo.org/records/7711810),
DOI 10.5281/zenodo.7711810.

**Licence.** MIT, Copyright (c) 2023 Patrick Helber. The full text is in [LICENSE](LICENSE), copied
from the [official repository](https://github.com/phelber/EuroSAT). It covers the files in this
folder. The licence in the repository root covers TerraScope's code only.

**Imagery.** Contains modified Copernicus Sentinel data, under the
[Copernicus Sentinel data terms](https://sentinel.esa.int/documents/247904/690755/Sentinel_Data_Legal_Notice).

**Changes.** The 13 bands were reordered so that B8A follows B08, bands were named, and files were
rewritten as compressed GeoTIFF. Pixel values, size and coordinates are unchanged.

**Please cite:**

1. Helber et al. EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover
   Classification. IEEE JSTARS, 2019.
2. Helber et al. Introducing EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and
   Land Cover Classification. IGARSS, 2018, pp. 204-207.
