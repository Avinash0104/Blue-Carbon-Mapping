---
date: 2026-11-26
tags: [blue-carbon, evaluation, ideas]
---

# Better and more trustworthy predictions

Notes after the first RF and XGBoost run and the comparison with Dong et al. (2023). Nothing here is decided or built.
Status of the project: [[Context]]. Chronology: [[Log]].

## Where the baselines stand
- Test cells: RF RMSE 94.5, XGBoost 94.2 Mg/ha, R2 about 0.49, no winner. Null model 132.6.
- Spatial hold-out: RMSE 98.6 for both.
- Label-noise floor: RMSE about 81 [62, 100], R2 ceiling about 0.62 (wide interval).
- Weak points: dense stands underestimated (400+ Mg/ha bias about -163); member spread (median 5-6) far below the typical error (about 62).

## A. Better predictions
| Idea | Source | Expectation | Caution |
|---|---|---|---|
| Spatial context: attention U-Net and UNet++ | Plan; Dong | Main lever. Dong's gain over RF was modest (R2 +0.04, RMSE about -5%) | Already planned |
| GEDI label quality filters (canopy cover vs Sentinel-2 index; height vs PALSAR HV; sensitivity by canopy cover) | Dong | Targets label noise, the biggest limit | Filtering labels by agreement with an input inflates scores. Changes the label set and the split: needs a decision and `Project.md` update. Extra experiment only |
| Larger-window means and texture for RF and XGBoost | Own idea | Gives pixel models some context | Changes the shared inputs: separate ablation |
| More weight on high-biomass cells | Own idea | Less underestimation of dense stands | Usually costs overall RMSE |

Not worth doing: latitude/longitude inputs (memorises location; banned), more tuning (grids nearly flat).

## B. More trustworthy results
| Action | Why | When |
|---|---|---|
| Calibrate the uncertainty, for example against the out-of-fold errors, so ranges reflect real error | Member spread misses label noise and shared model error; RQ2 totals need honest ranges | Before the map |
| Report the spatial hold-out next to the random-split score | Random split is optimistic (about 3% in RMSE here, an upper bound) | Write-up |
| Report errors by biomass range and state the dense-stand bias, including its effect on carbon totals | Totals may be low in dense forest | Write-up |
| Quote the noise floor with its interval | Shows what any model could achieve | Write-up |
| Independent checks: field values, other biomass maps, aggregated accuracy | Test labels are GEDI-derived, so they cannot expose a label bias | After the map |
| Carbon totals under the second height-biomass equation | Equation choice is a large error source | After the map |
| Choose between experiments on cross-validation scores; touch the test score only for the final choice | The test scores have now been seen | Every experiment |
| Record training and prediction time per model | Cheap; Dong reports it | From the U-Nets on (re-time baselines) |
| Optional: U-Net without spatial context | Isolates the value of context (RQ1) | If compute allows |

## Reading Dong et al. (arXiv 2311.03067)
Forest-wide study in Guangdong, not mangroves: RF R2 0.62 / RMSE 45.9, attention U-Net 0.66 / 43.7. Different labels, units and split, so scores are not comparable. Abstract and body values disagree; "5-fold cross-validation" is mentioned but only the best run is shown. No intervals, null model, spatial check, field validation or uncertainty validation.

## C. Outlier pixels in the U-Net maps (found 2026-12-07; open, to be handled with the final map)
**What:** a few pixels have inputs far outside the training range (for example Sentinel-1 VH of -7.1 dB, or HV/HH of -10.4 dB), and the U-Nets extrapolate: attention U-Net 106 pixels and UNet++ 427 pixels outside the label range 49.6-909.5 Mg/ha (UNet++ also 215 negative, minimum -5,819, maximum 11,131), in about two 1 km spots. RF and XGBoost cannot extrapolate and show none.
**How much it matters (measured on the current maps):** the state-wide mean biomass changes by 0.0002% and 0.0004% if they are clipped; uncertainty (std over members) above 200 Mg/ha in 1,700 (0.006%) and 7,749 (0.03%) pixels, maximum 19,035; typical std 17 and 21. Pictures and totals are not visibly affected; district means of the uncertainty could be, if a small district holds one of the spots (not checked).
**Not applied to the current maps.** Options for the final map:

| Option | Why | Needs the model again? | Caution |
|---|---|---|---|
| 1. Clamp each input channel to its training range (wide percentiles of training pixels, not the raw min and max) before the network | Treats the cause: the network only sees values like those it was trained on; the standard fix for out-of-range inputs | Yes (about 20 min for both U-Nets on the laptop) | Limits from training data only; per-pixel values are noisier than the 3 x 3 cell means, so use wide percentiles; apply the same rule to all four models for fairness |
| 2. Treat an out-of-range channel as missing (fill with the training mean, as for PALSAR gaps) | Same rule as the project's existing missing-value rule (Project.md 2.4), nothing new to explain | Yes | Only the affected channel is replaced, the rest of the pixel is kept |
| 3. Clip the member maps to 49.6-909.5 Mg/ha before averaging | Simple, no threshold to choose; these are the only values the labels can take (height cap 33.9 m); keeps the std map bounded and removes negatives | No (post-processing of the GeoTIFFs) | Repairs the range, not the value: a clipped pixel is plausible but still wrong; a decision on negative predictions that Project.md leaves to the mapping stage, so record it there |
| 4. Write a flag layer of the affected pixels (any channel clamped or any member outside the label range) | Keeps the fix honest: the web app and the write-up can say how many pixels and where | Needs 1 or 2 to flag inputs; the output-range flag does not | Small extra raster |
| 5. Leave the pixels but report robust uncertainty summaries (median, percentiles) per district and mask flagged pixels in totals | Honest and cheap; avoids a few pixels dominating a mean | No | Leaves artefacts in the raster the web app shows |
| 6. Do nothing and state it in the limitations | Impact measured as negligible for totals | No | Spikes remain in the uncertainty map and in any small-area statistic |

**Suggested when the final map is made:** 1 or 2 (cause) together with 3 (safety net) and 4 (flag), applied to every model that is mapped, and Project.md updated at that point. If the models are not run again, 3 and 5 are the no-rerun route.
