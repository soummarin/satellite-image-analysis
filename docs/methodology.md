# Methodology

## Leakage control

EuroSAT patches are assigned to splits in 50 km blocks, with a gap of 5 km between patch
centres, measured on the EPSG:3035 map (at least 4.9 km on the ground).
The random split is trained too, only to estimate how optimistic it is. Its test set differs from the
spatial one, so the two are also compared on the test patches they share. OSCD keeps its
official cities. The 409 Dynamic World consensus tiles are reserved for testing.

Models are selected on validation data. Test scores are computed after training and stored with a
timestamp. The uncertainty and cloud studies reuse the same test patches. `configs/experiments_cpu.yaml` was fixed before its test scores were seen.

## A fair RGB comparison

RGB and multispectral models share architecture, initialisation, training patches, epochs, learning
rate, augmentation and seeds. Only the first convolution differs in width. Nothing was tuned
separately for either input. The multispectral input
has ten bands: the 60 m bands B01, B09 and B10 describe the atmosphere and are left out.

Pretrained comparisons form a separate study. ImageNet weights exist for RGB only, so comparing them
with an untrained multispectral model would measure pretraining, not bands.

## Training

AdamW with a one-cycle schedule, cross-entropy loss (plus Dice for pixel tasks), random flips and
quarter turns. Mixed precision is used on CUDA only. Checkpoints are written after every epoch. A
test stops a run half-way, resumes it and checks that weights and losses equal an uninterrupted run.

## Statistics

- Three seeds for main comparisons. The training subset is the same for all seeds, so seeds show
  noise from initialisation and ordering.
- Intervals come from 2,000 bootstrap draws of whole 50 km blocks, cities or tiles. Seeds are drawn
  too. Resampling single patches or pixels would give intervals that are far too narrow.
- A difference is called better or worse only if its 95% interval excludes zero. Intervals are not
  corrected for the number of comparisons.

## Uncertainty

- **Monte Carlo dropout:** 20 passes with dropout active in the classification head.
- **Deep ensemble:** five seeds, probabilities averaged.
- **Temperature scaling:** one number fitted on validation data.

They are compared by calibration error (15 bins), negative log likelihood, the chance that a wrong
answer looks less certain than a right one (error AUROC), and the area under the risk-coverage
curve (AURC, lower is better).

## Cloud

Only single ResNet18 networks were tested under cloud.

1. **Simulated:** fractal cloud masks with exact cover of 5, 10, 20 and 40%, blended toward an
   approximate cloud reflectance. The same clouds hit every model. There are no shadows.
2. **Natural:** planned with CloudSEN12+ and cloudy scenes of the same places. Not run.

## Change detection

This section describes planned work. No experiment has been run, and the baseline is not yet connected
to the experiment runner.

The baseline is the length of the spectral change vector after matching each band by median and
spread. Its threshold is chosen on validation cities. Months between two dates never count as proof
of no change: a stable reference area needs its own evidence.

## Algeria

Tlemcen and Oran have no independent labels, so results there will be descriptive. If reference
points are made, use this protocol:

1. Draw about 200 points per site, stratified by predicted class, at least 100 m apart.
2. Hide the prediction. Label from a very-high-resolution image within six months of the scene.
3. Record class, confidence (sure, likely, guess) and the image date.
4. A second person relabels 50 points. Report Cohen's kappa.
5. Estimate accuracy and area with weights for the stratified design.
