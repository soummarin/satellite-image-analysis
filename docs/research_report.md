# Multispectral Land-Cover Classification with Uncertainty: Interim Report

**Scope.** This report covers completed work: patch classification, its uncertainty, and the
reliability of published labels. It is the first part of a planned study on multi-temporal change
detection. **No segmentation or change-detection model has been trained on real data.**

**Review.** No independent review of this work has been recorded yet.

## Abstract

We ask how well deep networks read land cover from Sentinel-2 images and how far their confidence can
be trusted. Three classifiers were trained on EuroSAT with RGB and ten-band input under equal
conditions, using a split that keeps test patches about 5 km or more from training patches. Ten bands
raise macro F1 by 11.5 to 14.9 points, with every 95% interval above 8 points. A network scored on a
random split looks 4.7 points better, but on a different test set. On the patches both splits share,
the gap is 2.5 points (95% interval 0.4 to 4.7). On clear images a five-member ensemble is more
accurate and better calibrated than an unscaled single network. Under simulated cloud, single
networks lose accuracy while their stated confidence rises again. In a second study, published
Dynamic World predictions match expert labels on 73.8% of pixels. Filtering them by confidence raises
agreement but removes almost all shrub, grass and flooded vegetation. Training used a reduced budget,
and no segmentation or change-detection model has been trained on real data.

## 1. Introduction

Satellite benchmarks report high scores, yet two questions often stay open. Did neighbouring patches
leak from training into test? Did the compared models start from equal positions? This study controls
both, then asks whether the models know when they are wrong.

Six questions were set: the value of extra bands, transfer to new regions, learned change detection
against differencing, the effect of cloud, the value of uncertainty, and the effect of place and
season. This report answers the first for a reduced training budget, the
fifth for clear images, and small parts of the fourth and sixth. The second and third are open.

## 2. Related work

EuroSAT [1] introduced 27,000 labelled Sentinel-2 patches and reported 98.57% accuracy. That figure
cannot be compared with ours: it used a different split, more data and pretrained networks. Dynamic
World [2] provides global land-cover predictions with human training labels. OSCD [3] is a Sentinel-2
benchmark for urban change, and fully convolutional Siamese networks [4] were proposed for it.
ChangeFormer [5] brought hierarchical transformers to the task. U-Net [6], DeepLabV3+ [7] and
SegFormer [8] are the segmentation designs prepared here. For uncertainty we use Monte Carlo
dropout [9], deep ensembles [10] and temperature scaling [11]. Grad-CAM [12] provides explanations.

## 3. Data

**EuroSAT multispectral.** 27,000 patches of 64 × 64 pixels, Level-1C, 13 bands, ten classes, MIT
licence. The download matched the published checksum, and every file passed checks on size, bands and
coordinates.

**Dynamic World test tiles.** 409 tiles with expert consensus and the published probabilities, CC BY
4.0. After masking, 68 million pixels remain.

OSCD, LEVIR-CD and the Dynamic World training tiles were not reachable. See [datasets.md](datasets.md).

## 4. Method

Patches were grouped into 50 km blocks and whole blocks assigned to training, validation or test.
Training patches within 5 km of a held-out patch were dropped. Distances are
measured between patch centres on the EPSG:3035 map. The smallest test distance is 5.0 km on that map
and 4.9 km on the ground; the median is 27.7 km. In a random split, 40% of test patches touch a training patch.

A small CNN, ResNet18 and EfficientNet-B0 were trained from random weights on RGB or on the ten 10 m
and 20 m bands. All runs share 4,000 training patches, six epochs, optimiser, augmentation and
seeds 0 to 2. Training used no
test data. The uncertainty and cloud studies later reused the same test patches. Two extra seeds complete a five-member
ResNet18 ensemble.

Intervals come from 2,000 paired bootstrap draws over the 256 test blocks and over seeds. Details are
in [methodology.md](methodology.md).

## 5. Results

### 5.1 Ten bands against RGB

| Architecture | RGB | Ten bands | Difference, points (95% interval) |
| --- | --- | --- | --- |
| Small CNN | 0.767 | **0.882** | +11.5 (8.6 to 14.8) |
| ResNet18 | 0.745 | 0.860 | +11.5 (8.6 to 14.7) |
| EfficientNet-B0 | 0.657 | 0.806 | +14.9 (12.0 to 18.0) |

Rivers gain 27 to 33 points of F1, and highways 17 to 31. Residential areas gain under 2 points.

### 5.2 Architectures

The small CNN leads ResNet18 by 2.1 points with ten bands (0.8 to 3.6) and has 28 times fewer
parameters. EfficientNet-B0 trails. Validation curves were still rising, so this ranking applies to
the reduced budget only.

### 5.3 Leakage

ResNet18 with ten bands scores 0.860 on the spatial split and 0.908 on the random split, a difference
of 4.7 points. The two splits have different test sets, so this mixes leakage with test difficulty.

The splits share 1,094 test patches. On those, networks trained on the spatial split score 0.859 and
networks trained on the random split 0.885. The gap is **2.5 points (95% interval 0.4 to 4.7)**. This
re-reads stored predictions and involves no new training. It still combines two effects: neighbours
in training, and training data from every region.

### 5.4 Uncertainty on clear European images

| Method | Accuracy | Calibration error | Error AUROC |
| --- | --- | --- | --- |
| Single network, mean of five | 86.3% | 0.029 | 0.880 |
| Temperature scaled | 86.3% | 0.014 | 0.878 |
| Monte Carlo dropout | 86.2% | 0.026 | 0.880 |
| Ensemble of five | 87.6% | 0.014 | 0.891 |

Keeping the most certain 80% of ensemble predictions cuts the error rate from 12.4% to 4.8%. Dropout
changes little, because it is active only in the last layer.

### 5.5 Simulated cloud

| Cover | Macro F1, RGB | Macro F1, ten bands | Confident errors, ten bands |
| --- | --- | --- | --- |
| 0% | 0.745 | 0.860 | 2.1% |
| 10% | 0.248 | 0.619 | 5.5% |
| 20% | 0.108 | 0.325 | 14.9% |
| 40% | 0.035 | 0.098 | 53.2% |

These are single ResNet18 networks, averaged over three seeds. The ensemble was not tested under cloud.
Cover applies to every patch, so "40%" means that 40% of each 640 m patch is hidden. A confident error
is a wrong answer given with over 90% probability. Mean entropy rises up to 20%
cover for ten bands, then falls. In a sample of 300 cloudy patches at 40% cover, 246 were called
industrial, the brightest class.

### 5.6 Dynamic World as training labels

Agreement with experts is 73.8% (71.8% to 75.6%), equal to the published figure, and mean IoU is
0.536. Agreement is 59% within three pixels of a border and 79% elsewhere. Water (IoU 0.86) and built
area (0.78) are reliable; grass (0.19) is not. The probabilities are underconfident, with a
calibration error of 0.20.

Accepting only pixels above 0.6 probability raises agreement to 93.0% and keeps 45% of pixels. It
keeps 0.4% of the pixels predicted as shrub, 1.7% of flooded vegetation and 4.7% of grass.

### 5.7 Three tiles in Algeria

Three expert tiles lie in the Kabylie region of north-east Algeria: two on the coast and one inland.
They compare Google's published model with experts. **None of the models trained here was evaluated in
Algeria.** On the inland tile, experts mapped 4.99 km² of shrub and the model 1.01 km², while its tree
area is 3.98 km² larger. These are net areas inside the labelled half of the tile. The observation
describes one tile and supports no accuracy claim for Algeria. Tlemcen and Oran were not examined.

## 6. Statistical notes

Nine paired comparisons were made and none corrected for multiplicity. The band effects are far
from zero and would survive one. The 2.1-point architecture gap is less secure. Three seeds give a rough view of training
noise. The ensemble is a single ensemble, so its scores have no spread.

## 7. Discussion

The spectral gain appears in all three architectures and is largest where RGB is ambiguous. On shared
patches, the optimism of a random split is about as large as the gap between the two best
architectures, so the choice of split can matter as much as the choice of model.

Uncertainty needs a second line of defence. It worked on images like the training data. Single networks
failed under simulated cloud, in the dangerous direction. Input checks, cloud masks and refusal rules must come first.

Confidence filtering of pseudo-labels improves the average by discarding the classes that need
examples most. Human labels are best spent on those classes.

## 8. Limitations

Training budget was reduced. EuroSAT covers Europe and has no dates. Clouds were simulated without
shadows and with approximate brightness, so the size of the collapse is specific to that simulation.
Expert consensus leaves out pixels where experts were unsure. Questions 2 and 3 and all seasonal
analysis have no results. Full list: [limitations.md](limitations.md).

## 9. Conclusion

With a reduced training budget and European data, ten-band input clearly improves land-cover
classification, and evaluation without spatial separation is optimistic. Uncertainty is useful on
clear images, and single networks lose it under simulated cloud. Whether learned detectors outperform
differencing for change on Sentinel-2 remains open: no such experiment has been run.

## References

1. Helber et al. EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover
   Classification. IEEE JSTARS, 2019. <https://doi.org/10.1109/JSTARS.2019.2918242>
2. Brown et al. Dynamic World, Near real-time global 10 m land use land cover mapping. Scientific
   Data, 2022. <https://doi.org/10.1038/s41597-022-01307-4>
3. Daudt et al. Urban Change Detection for Multispectral Earth Observation Using Convolutional Neural
   Networks. IGARSS, 2018. <https://arxiv.org/abs/1810.08468>
4. Daudt et al. Fully Convolutional Siamese Networks for Change Detection. 2018.
   <https://arxiv.org/abs/1810.08462>
5. Bandara and Patel. A Transformer-Based Siamese Network for Change Detection. 2022.
   <https://arxiv.org/abs/2201.01293>
6. Ronneberger et al. U-Net: Convolutional Networks for Biomedical Image Segmentation. 2015.
   <https://arxiv.org/abs/1505.04597>
7. Chen et al. Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation. 2018.
   <https://arxiv.org/abs/1802.02611>
8. Xie et al. SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. 2021.
   <https://arxiv.org/abs/2105.15203>
9. Gal and Ghahramani. Dropout as a Bayesian Approximation. 2015. <https://arxiv.org/abs/1506.02142>
10. Lakshminarayanan et al. Simple and Scalable Predictive Uncertainty Estimation using Deep
    Ensembles. 2016. <https://arxiv.org/abs/1612.01474>
11. Guo et al. On Calibration of Modern Neural Networks. 2017. <https://arxiv.org/abs/1706.04599>
12. Selvaraju et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.
    2016. <https://arxiv.org/abs/1610.02391>
