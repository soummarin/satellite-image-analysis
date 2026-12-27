# Progress record

"Done" means completed on real data, or for software, tested. Everything else is planned or partial.

| Stage | State | Evidence |
| --- | --- | --- |
| 1. Repository | Done | Package installs in a clean environment |
| 2. Data | Partly | EuroSAT and Dynamic World test tiles verified. OSCD, LEVIR-CD and Dynamic World training tiles not downloaded. 20-tile alignment check and Algerian scene check wait for Earth Engine |
| 3. Classification | Done at a reduced budget; the full study is planned | 23 runs, notebooks 03 and 06 |
| 4. Segmentation | Code only | Tests on generated scenes; notebook 04 studies published predictions |
| 5. Change detection | Code only | Tests on generated scenes; notebook 05 reports no score |
| 6. Robustness | Partly | Uncertainty on clear images done. Simulated cloud done for single networks only. Natural cloud, season and regions not started |
| 7. Geospatial | Done as software | Area within 0.5% in four projections; exports tested. No regional accuracy measured |
| 8. Application | Done for classification | Segmentation and change work end to end with models trained in tests |
| 9. Verification | Done where possible | Docker, MPS, CUDA and Kaggle not run |
| 10. Portfolio | Done | README, report, screenshots, ten executed notebooks |

## Next steps

1. Connect the differencing baseline and check the OSCD label link.
2. Run `configs/experiments.yaml` on Kaggle with the `cls_main` and `chg_main` studies.
3. Connect Earth Engine and run `python scripts/export_dw_imagery.py --check 20`.
4. If at least 90% of testable tiles align, export the training tiles and train segmentation.
5. List scenes for Tlemcen and Oran with `scripts/export_sentinel2.py`.
