"""What each dataset is, where it comes from, and what it may be used for."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class RemoteFile:
    name: str
    url: str
    size_mb: float | None = None
    md5: str | None = None


@dataclass(frozen=True)
class Dataset:
    key: str
    title: str
    task: str
    source: str
    licence: str
    label_origin: str
    limits: str
    files: tuple[RemoteFile, ...] = ()
    manual: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


_ZENODO = "https://zenodo.org/records/{rec}/files/{name}?download=1"
_IMT = "https://partage.imt.fr/index.php/s/{key}/download"
_OSCD = "Onera Satellite Change Detection dataset - "

CATALOG: dict[str, Dataset] = {
    "eurosat_ms": Dataset(
        key="eurosat_ms",
        title="EuroSAT multispectral",
        task="Land-cover classification",
        source="https://zenodo.org/records/7711810",
        licence="MIT, Copyright (c) 2023 Patrick Helber; Copernicus Sentinel data terms (imagery)",
        label_origin="Human, one label per 64 x 64 patch",
        limits="Patch labels only, never usable as segmentation masks. Europe only. "
        "No acquisition dates in the files.",
        files=(
            RemoteFile(
                "EuroSAT_MS.zip",
                _ZENODO.format(rec=7711810, name="EuroSAT_MS.zip"),
                2100,
                "091174add3c8e680a49244acf185b9f0",
            ),
        ),
    ),
    "dynamic_world_test": Dataset(
        key="dynamic_world_test",
        title="Dynamic World test tiles",
        task="Pseudo-label reliability; expert consensus reference",
        source="https://zenodo.org/records/4766508",
        licence="CC BY 4.0",
        label_origin="Expert consensus (reference) and model probabilities (pseudo-labels)",
        limits="Model probabilities are predictions, not ground truth.",
        files=(
            RemoteFile(
                "dw_test.zip",
                _ZENODO.format(rec=4766508, name="dw_test.zip"),
                3900,
                "9bff6f3fc346cf458ab21a5478f5a9fe",
            ),
        ),
    ),
    "dynamic_world_train": Dataset(
        key="dynamic_world_train",
        title="Dynamic World human-labelled training tiles",
        task="Semantic segmentation",
        source="https://doi.pangaea.de/10.1594/PANGAEA.933475",
        licence="CC BY 4.0",
        label_origin="Human: about 4,000 expert tiles and 20,000 non-expert tiles",
        limits="Masks only. Imagery must be exported by source scene ID.",
        manual="Download the tile archives from the PANGAEA page into "
        "data/raw/dynamic_world_train, then run scripts/export_dw_imagery.py.",
    ),
    "oscd": Dataset(
        key="oscd",
        title="Onera Satellite Change Detection (OSCD)",
        task="Multispectral change detection",
        source="https://ieee-dataport.org/open-access/oscd-onera-satellite-change-detection",
        licence="Listed as both CC BY 4.0 and CC BY-NC-SA; treated as non-commercial",
        label_origin="Human, urban change masks",
        limits="24 city pairs. Urban change only.",
        files=(
            RemoteFile(
                f"{_OSCD}Images.zip",
                _IMT.format(key="gKRaWgRnLMfwMGo"),
                489,
                "c50d4a2941da64e03a47ac4dec63d915",
            ),
            RemoteFile(f"{_OSCD}Train Labels.zip", _IMT.format(key="2D6n03k58ygBSpu"), 0.13),
            RemoteFile(f"{_OSCD}Test Labels.zip", _IMT.format(key="gpStKn4Mpgfnr63"), 0.08),
        ),
        manual="If the mirror fails, download the three zips from IEEE DataPort with a free "
        "account and place them in data/raw/oscd.",
    ),
    "levir_cd": Dataset(
        key="levir_cd",
        title="LEVIR-CD",
        task="RGB building change detection (separate benchmark)",
        source="https://justchenhao.github.io/LEVIR/",
        licence="Academic use only; imagery under Google Earth terms",
        label_origin="Human, building change masks",
        limits="0.5 m RGB from Texas. A different sensor, scale and domain from Sentinel-2.",
        manual="Download train.zip, val.zip and test.zip from the project page and extract "
        "them to data/raw/levir_cd/{train,val,test}.",
    ),
}
