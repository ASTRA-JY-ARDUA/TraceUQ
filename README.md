# TraceUQ

TraceUQ asks how the uncertainty of the input is transmitted through a vision model, and how much each input cell contributes to the uncertainty of the output.

Some parts of an image are clear and some are ambiguous: blurred, dark, noisy or occluded. We describe this by a set of plausible reliability maps of the image, pass every one of them through the model, and read the spread of the predictions as the output uncertainty. The model is built so that this output uncertainty can be split, with its sign, over the input cells, and so that the role of the clear context around an ambiguous region can be written in closed form.

![Five fixed observations traced through the pipeline](figures/pipeline_examples.png)

*Rows are fixed observations (four driving frames, one cardiac MRI slice), chosen by a rule and not by their result. Columns follow one observation through the pipeline: the model prediction, the mean input clarity of each 16 px cell, the output uncertainty $`U`$, the contribution $`c_j`$ of each input cell to the uncertainty $`U_B`$ of the target region $`B`$ (orange), and these contributions grouped into $`B`$ itself, clear cells outside $`B`$ and unclear cells outside $`B`$. Red adds to $`U_B`$, blue cancels part of it. The six parts of a row sum to $`U_B`$; the residual is between $`0.8\times10^{-5}`$ and $`9.2\times10^{-5}`$. The first column shows the prediction in place of the input image because the dataset images are not redistributed here.*

## Pipeline

1. **Observation.** The whole image, divided into cells of 16 × 16 px.
2. **Input distribution.** An optical clarity score $`S_j \in [0,1]`$ for every cell, evaluated under $`k = 16`$ settings of the scorer's scale and noise assumptions. The $`k`$ maps are the input states; $`u_j = \log(S_j + \varepsilon)`$ is the log-reliability of cell $`j`$.
3. **Model.** A frozen backbone gives a feature and a class evidence $`e_j`$ per cell. One fusion layer (below) combines the evidence of neighbouring cells, weighted by their reliability.
4. **Output and its uncertainty.** The variance of the predicted class probabilities over the $`k`$ input states, summed over a target region.
5. **Per-cell contribution.** The signed share of every input cell in that variance.

## Method

**Fusion.** For a token $`i`$ and the cells $`j`$ of its window $`N(i)`$,

```math
z_i = \sum_{j \in N(i)} a_{ij}\, e_j, \qquad
a_{ij} = \frac{w_{ij}}{D_i}, \qquad
w_{ij} = \exp(\kappa_{ij} + u_j), \qquad
D_i = \lambda_0 + \sum_{m \in N(i)} w_{im}. \qquad (1)
```

$`\kappa_{ij}`$ is a learned compatibility between the features of $`i`$ and $`j`$. The prior anchor $`\lambda_0`$ carries no evidence and receives the weight $`a_{i0} = \lambda_0 / D_i`$ that the window does not claim.

**Transmission.** The sensitivity of the fused logit to the reliability of one cell has a closed form,

```math
g_{ij} = \frac{\partial z_i}{\partial u_j} = a_{ij}\,(e_j - z_i), \qquad
\sum_{j \in N(i)} g_{ij} = a_{i0}\, z_i. \qquad (2)
```

To first order the output uncertainty is $`\sum_{j,k} \langle J_i g_{ij}, J_i g_{ik} \rangle \, \mathrm{Cov}(u_j, u_k)`$ with $`J_i`$ the softmax Jacobian, so it depends on the covariance between cells and not only on their variances. The exact uncertainty $`U`$ is allocated to the cells by integrating its gradient along the straight path from the mean input state to each state; the contributions satisfy $`\sum_j c_j = U`$ up to the quadrature error.

**Modulation by context.** Raising the weight of a context cell $`j`$ changes the channel from another cell $`k`$ to token $`i`$ by

```math
\frac{\partial \lVert g_{ik} \rVert^2}{\partial \log w_{ij}}
= -2\, a_{ij}\, a_{ik}^2\, \lVert e_k - z_i \rVert^2 \,(1 + \chi_{ijk}), \qquad
\chi_{ijk} = \frac{\langle e_k - z_i,\; e_j - z_i \rangle}{\lVert e_k - z_i \rVert^2}. \qquad (3)
```

The sign changes at $`\chi_{ijk} = -1`$. Context whose evidence agrees with the channel dilutes it; context whose evidence conflicts with it concentrates it. Summed over the image this gives two maps for every cell: the variance it *carries* to the output, $`C_j`$, and how much the output uncertainty changes when its mean reliability is raised, $`M_j`$. A clear and stable cell carries little, because it hardly fluctuates, but it can modulate a great deal.

## Code

```
traceuq/
  fusion.py        PriorRelFuse, the fusion layer of Eq. (1)
  attribution.py   output uncertainty, exact cell allocation, sensitivity and first-order propagation of Eq. (2)
  modulation.py    pair law of Eq. (3), carrier and modulator maps, the two-term modulation law
tests/             every identity above checked against automatic differentiation
examples/          a synthetic scene traced end to end
```

Requires Python 3.9 or later and PyTorch 2.

```bash
pip install -e .
python examples/quickstart.py
pip install pytest && pytest
```

```python
from traceuq import PriorRelFuse, allocate, log_reliability, region_weights

fuse = PriorRelFuse(dim=384, radius=3, prior=3.0, kernel='cosine', temperature=2.0)
kappa = fuse.compatibility(tokens)              # tokens (1, H, W, 384) from the backbone
u = log_reliability(clarity)                    # clarity (k, H, W), one map per input state
c, U_B = allocate(fuse, kappa, evidence, u, region_weights(region_mask))
```

`c` is the map of signed cell contributions and sums to `U_B`.

## Results

The two datasets below are where the method was measured. Both contain real ambiguous regions: adverse-weather driving scenes (ACDC; fog, night, rain, snow) and cardiac MRI (Sunnybrook for training and validation, the ACDC cardiac challenge data as a set never used in training). All models use a frozen DINOv3 ViT-S/16 backbone unless stated. A reading that was made after seeing the data is marked as post hoc.

### The equations hold on trained models

| | Cardiac MRI | Driving |
| --- | --- | --- |
| Models | 15 (5 configurations × 3 seeds) | 12 (6 configurations × 2 seeds) |
| Evaluated on | 269 Sunnybrook validation slices, 823 ACDC cardiac slices | 316 ACDC validation frames |
| Cell allocation, largest residual $`\lvert \sum_j c_j - U_B \rvert / U_B`$ | $`9.6\times10^{-5}`$ | $`4.9\times10^{-4}`$ |
| First-order vs. exact change of $`U_B`$ under context edits, rank correlation | 0.965 – 0.996 | 0.946 – 0.988 |
| Sign of Eq. (3) vs. measured change, 10 % weight change | 99.0 – 99.9 % | 99.9 % or higher |
| Sign of Eq. (3) vs. measured change, 50 % weight change | 94.6 – 99.4 % | 99.5 – 99.9 % |

The allocation was checked on 30 slices per cardiac set and 40 driving frames for every model. With a ConvNeXt-Tiny backbone in place of the ViT (6 cardiac models) the largest residual is $`3.0\times10^{-4}`$, the sign agreement at a 10 % weight change is 99.2 – 99.6 % and the rank correlation 0.86 – 0.97.

### Clear context carries little and modulates much

![Carrier and modulator maps](figures/carrier_modulator.png)

*Same layout: one fixed observation per row. The carrier map $`C_j`$ and the modulator map $`M_j`$ are drawn on the same scale. The scatter compares the two-term law with the exact $`M_j`$; the bars give the share of clear cells in each map.*

The closed-form law for $`M_j`$ (a weight term, which is Eq. (3) summed over the image, plus a confidence term) was compared cell by cell with the exact derivative.

| | Driving | Cardiac MRI |
| --- | --- | --- |
| Rank correlation, law vs. exact | 0.97 | 0.95 – 0.96 |
| Sign agreement | 98 – 99 % | 98 % |
| Clear cells next to ambiguous cells: share of carried variance | 1.5 – 2.3 % | 4 – 10 % |
| Clear cells next to ambiguous cells: share of modulation | 15 – 17 % | 20 – 34 % |

On driving the law and its criterion were fixed before evaluation. On cardiac MRI the weight term alone reached only 0.45 – 0.62; the confidence term was added after seeing that, so the cardiac row is a post hoc reading.

### The prior anchor

Without an anchor a token that distrusts its context can only fall back on itself, and its output uncertainty shrinks exactly when the context has been corrupted. The anchor gives the rejected weight somewhere else to go (`tests/test_fusion.py` shows the mechanism on a small case).

- With a dot-product kernel the compatibilities grew during training and the anchor received less than 0.03 % of the weight. A cosine kernel bounds them; the anchor then keeps 1.3 – 4.6 % on cardiac MRI and 2.1 – 4.8 % on driving.
- Replacing the nearby context of the cardiac boundary with another patient's changed the boundary uncertainty by −13 to −33 % in the self-dominated configuration and by −5 to +6 % with the cosine kernel and $`\lambda_0 = 3`$ (Sunnybrook, three seeds). On the external ACDC cardiac set the drop only shrank, from −48 to −60 % to −31 to −47 %.
- On driving the cosine kernel cost accuracy: mIoU 0.50 – 0.53 against 0.53 – 0.54 with the dot-product kernel.

### Next to sampling-based uncertainty

Driving, 406 ACDC validation frames, same frozen backbone and training recipe for every row.

| Method | Forward passes | mIoU | NLL | Pixel-error AUROC (entropy) |
| --- | --- | --- | --- | --- |
| Single model | 1 | 0.534 | 0.324 | 0.900 |
| MC Dropout | 16 | 0.536 | 0.321 | 0.902 |
| Test-time augmentation | 8 | 0.533 | 0.325 | 0.900 |
| Deep ensemble | 5 | 0.536 | 0.318 | 0.905 |
| Fusion layer, dot-product kernel, no anchor | 1 | 0.538 | 0.320 | 0.906 |
| Fusion layer, cosine kernel, $`\lambda_0 = 3`$ (three settings) | 1 | 0.512 – 0.529 | 0.324 – 0.334 | 0.901 – 0.904 |

The fusion models stay in the accuracy range of the baselines with one forward pass. They are not better predictors; what they add is the allocation to input cells, which the sampling methods do not give.

On cardiac MRI all methods are close on the Sunnybrook validation set (end-diastolic Dice 0.90 – 0.92). On the external set the heads without the fusion layer lost most of their end-systolic accuracy (Dice 0.00 – 0.43) and the fusion models kept 0.61 – 0.78. Every method was trained once with the same recipe and none was tuned separately, so we read this as a property of the local fusion head and not as a statement about uncertainty estimation.

### Limits

- **$`U`$ is not an error detector.** Ranking pixels by $`U`$ finds errors worse than ranking them by predictive entropy: AUROC 0.77 – 0.82 against 0.90 on driving, 0.51 – 0.63 against 0.62 – 0.71 on cardiac MRI. $`U`$ is the variance caused by the input states, not the model's uncertainty about the class. Its use is the map of which cells carry and modulate it.
- **$`U`$ alone is far too narrow as an error bar.** The ejection-fraction error is 7 – 31 times the spread that the input states induce in one model. Adding the variance between three seeds by the law of total variance brings the ratio to 1.1 – 2.3.
- **The direction of the context effect is not settled** on data from another source, as the external cardiac numbers above show.
- **Scale of the evidence.** Two or three seeds per configuration, one backbone family with one CNN check, and two datasets.

## Not included

The clarity scorer, the training and evaluation pipelines, the datasets and the trained weights are not in this repository. ACDC, Sunnybrook and the ACDC cardiac data are distributed under their own terms, and the figures here contain model outputs only.

## References

- C. Sakaridis, D. Dai, L. Van Gool. ACDC: The Adverse Conditions Dataset with Correspondences for Semantic Driving Scene Understanding. ICCV 2021.
- P. Radau et al. Evaluation Framework for Algorithms Segmenting Short Axis Cardiac MRI. The MIDAS Journal, 2009.
- O. Bernard et al. Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis: Is the Problem Solved? IEEE Transactions on Medical Imaging, 2018.
- O. Siméoni et al. DINOv3. 2025.
- Y. Gal, Z. Ghahramani. Dropout as a Bayesian Approximation. ICML 2016.
- B. Lakshminarayanan, A. Pritzel, C. Blundell. Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. NeurIPS 2017.
