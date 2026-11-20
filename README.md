# Reproducing data in "Single‐Cell Transcriptomic Profiling and Machine Learning Integration Unveil Stromal Cell Heterogeneity in Endometriosis" with a random number generator

**Summary**

- The plotted positions of 51 of the 58 dots of the volcano plot in Figure 3 and of all 718 dots of the six-panel "Expression" by "State" strip plot in Figure 5d (1,538 coordinates) equal the output of NumPy's legacy generator seeded with 42, to within 0.01 pt of the PDF page (largest difference 0.003 pt). `python replay.py` reproduces all 1,538.
- Recipe: Figure 3 x = `uniform(-12, 12)`, y = `uniform(0, 170)`. Figure 5d: 18 consecutive groups (6 genes x 3 states) of 40 dots, each `lognormal(ln m, 0.6)` (y) followed by `uniform(-0.18, 0.18)` jitter (x), with round means m from 0.5 to 5.
- The paper presents them as panels of its results figures ("Analysis of ectopic endometrial cell types and gene expression in EMs"; "Cell–cell communication and signaling pathways in ectopic endometrium"), from "scRNA‐seq data from 162,485 cells across 46 EMs patients". It never says the values were simulated, and its data are "available from the corresponding author upon reasonable request".
- Unconstrained fits return round constants (means 3.5, 5, 2, ...; sigma 0.6000; jitter ±0.1800; bounds −12, 12, 0, 170), and Figure 3 dots 1–7 sit at round numbers (x −9.5, −7, −5.5, −4, −3, 8, 10; y 155, 130, 115, 100, 90, 85, 80), not at draws.

## Paper

Zhang H, Luo Y. "Single‐Cell Transcriptomic Profiling and Machine Learning Integration Unveil Stromal Cell Heterogeneity in Endometriosis". *Human Mutation* 2026; 2026: 5565366.
DOI: [10.1155/humu/5565366](https://doi.org/10.1155/humu/5565366) · Europe PMC: [PMC13106875](https://europepmc.org/article/PMC/PMC13106875)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Two vector figures of the article PDF (pages 13 and 22). The dot positions have no printed digits; `extract_figure_points.py` reads each dot's centre from the PDF and converts it to axis units with the tick marks.

- **Figure 3** (page 13): a plot titled "Volcano plot (stromal-1 modules)" (text printed in the figure, not in the article XML), x axis "Average log2 (fold change)", y axis "–log10 (Adj. P-value)", 58 dots coloured red, grey or blue, ten of them labelled "Stromal–1–M1" ... "Stromal–1–M56". The caption of Figure 3 reads "(a, c) Panels A and C visualize ectopic endometrial cell clustering based on gene expression" and "(f, g) Panels F and G show the expression patterns of selected genes (e.g., HOXA10 and MMP9) across the t‐SNE plot". It does not describe a volcano plot, and the article text does not mention one.
- **Figure 5d** (page 22, "FIGURE 5 | (CONTINUED)"): six panels labelled ACAP3, C1orf159, CCNL2, HES4, LINC01409 and UBE2J2 with y axis "Expression" (logarithmic, 0.1 to 10.0) and x axis "State" (1, 2, 3), 40 dots per gene and state. The Figure 5 caption says "(b–d) Panels b–d visualize interactions between ectopic endometrial cell types", and Results 3.5 says "Stromal cells have strong interactions with epithelial cells and endothelial cells (Figure 5d)". The text names none of these six genes.
- Methods: "We analyzed comprehensive transcriptomic data from the Gene Expression Omnibus (GEO) and Human Endometrium Database (HED), including scRNA‐seq data from 162,485 cells across 46 EMs patients." Statistical analysis: "Graphs were generated using GraphPad Prism 9.0." Data Availability Statement: "The data that support the findings of this study are available from the corresponding author upon reasonable request." No sentence of the article mentions simulated values.

## Finding

```python
import numpy as np

rs = np.random.RandomState(42)                  # np.random.seed(42)

# Figure 3, volcano plot: 58 dots (dots 8-58 are reproduced; dots 1-7 hold round numbers)
fig3_x = rs.uniform(-12, 12, 58)                # draws 0-57
fig3_y = rs.uniform(0, 170, 58)                 # draws 58-115
rs.random_sample(7443 - 116)                    # draws 116-7442: no published value matched

# Figure 5d, strip plot: 6 genes x 3 states, 40 cells each; m = mean expression of the state
genes = {"ACAP3": [3.5, 5, 2], "C1orf159": [2, 4.5, 1.5], "CCNL2": [2.5, 4, 2],
         "HES4": [0.5, 3.5, 1], "LINC01409": [1.5, 3, 1], "UBE2J2": [1, 3.5, 0.8]}
fig5d = {}
for gene, means in genes.items():
    for state, m in enumerate(means, start=1):
        expression = rs.lognormal(np.log(m), 0.6, 40)        # y (log axis), 40 draws
        x = state + rs.uniform(-0.18, 0.18, 40)              # horizontal jitter, 40 draws
        fig5d[(gene, state)] = (x, expression)

print(fig3_x[7], fig3_y[7], fig5d[("ACAP3", 1)][1][0])
```

- **Figure 3:** dot k (k = 8 to 58, in drawing order) has x = `fig3_x[k-1]` and y = `fig3_y[k-1]`: stream positions 7–57 and 65–115 (0-based). Dots 1–7 are not draws 0–6.
- **Figure 5d:** after 7,443 draws, each group takes 40 normals then 40 uniforms of the same stream, genes in the order above and states 1, 2, 3 within a gene. Dots are drawn in the order of the draws. Expression is `exp(ln m + 0.6 z)`, unrounded; the horizontal position is the state number plus the jitter.
- No derived columns. The paper reports no number for either plot.
- The 7,327 draws between the two figures (positions 116–7442) are not matched to any value.
- The paper does not say the values were simulated.

`python replay.py` compares every dot with its generated value and ends with:

```
1538 of 1538 plotted coordinates reproduced within 0.01 pt (Figure 3: dots 8-58, x and y; Figure 5d: all 718 dots, x and y)
```

## Published vs generated values

`published` is read off the axis in the PDF, `generated` is the recipe's value. `compare.csv` has all 769 reproduced dots.

Figure 3 (dots 8–10, 57, 58):

<table>
<tr><th rowspan="2">dot</th><th rowspan="2">colour</th><th colspan="3">x: Average log2 (fold change)</th><th colspan="3">y: &#8211;log10 (Adj. P-value)</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>8</td><td>red</td><td>8.7882</td><td>8.7882</td><td>-1.75e-05</td><td>92.2587</td><td>92.2583</td><td>3.26e-04</td></tr>
<tr><td>9</td><td>grey</td><td>2.4268</td><td>2.4268</td><td>9.72e-06</td><td>23.9572</td><td>23.9571</td><td>6.18e-05</td></tr>
<tr><td>10</td><td>grey</td><td>4.9937</td><td>4.9937</td><td>-1.87e-06</td><td>136.3735</td><td>136.3735</td><td>3.33e-05</td></tr>
<tr><td>57</td><td>red</td><td>-9.8762</td><td>-9.8762</td><td>3.00e-05</td><td>107.6788</td><td>107.6786</td><td>1.91e-04</td></tr>
<tr><td>58</td><td>red</td><td>-7.2964</td><td>-7.2964</td><td>3.13e-05</td><td>148.1484</td><td>148.1483</td><td>1.40e-04</td></tr>
</table>

Figure 5d (first, second and last dot of ACAP3 State 1, then selected dots; `draw` is the position among the group's 40 draws):

<table>
<tr><th rowspan="2">gene</th><th rowspan="2">state</th><th rowspan="2">dot</th><th rowspan="2">draw</th><th colspan="3">x: State</th><th colspan="3">y: Expression</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>ACAP3</td><td>1</td><td>1</td><td>1</td><td>1.1107</td><td>1.1107</td><td>-2.06e-06</td><td>1.5476</td><td>1.5477</td><td>-1.14e-04</td></tr>
<tr><td>ACAP3</td><td>1</td><td>2</td><td>2</td><td>0.8594</td><td>0.8594</td><td>1.87e-06</td><td>7.3111</td><td>7.3115</td><td>-4.08e-04</td></tr>
<tr><td>ACAP3</td><td>1</td><td>40</td><td>40</td><td>1.0506</td><td>1.0506</td><td>-3.99e-06</td><td>4.6387</td><td>4.6391</td><td>-3.19e-04</td></tr>
<tr><td>ACAP3</td><td>2</td><td>1</td><td>1</td><td>2.0740</td><td>2.0740</td><td>1.21e-06</td><td>4.0530</td><td>4.0533</td><td>-2.35e-04</td></tr>
<tr><td>CCNL2</td><td>3</td><td>38</td><td>40</td><td>3.1517</td><td>3.1517</td><td>-4.79e-06</td><td>1.6280</td><td>1.6279</td><td>2.14e-05</td></tr>
<tr><td>UBE2J2</td><td>3</td><td>1</td><td>1</td><td>2.9426</td><td>2.9426</td><td>-7.34e-06</td><td>0.9743</td><td>0.9743</td><td>2.95e-05</td></tr>
<tr><td>UBE2J2</td><td>3</td><td>40</td><td>40</td><td>2.9842</td><td>2.9842</td><td>-5.80e-06</td><td>0.4437</td><td>0.4437</td><td>6.02e-06</td></tr>
</table>

## Figure overlays

Red ring: a published dot the generator reproduces. Black `+`: the generated value. Grey ring: a dot that is not reproduced (`python make_overlays.py`).

![Figure 3: 51 of 58 dots reproduced](overlays/figure_3_overlay.png)
Figure 3 of Zhang et al. 2026 (CC BY 4.0), with markers added.

![Figure 5: 718 of 718 dots of panel d reproduced](overlays/figure_5_overlay.png)
Figure 5 (panel d) of Zhang et al. 2026 (CC BY 4.0), with markers added.

![Figure 5d, ACAP3 State 1, close-up](overlays/figure_5_zoom_acap3_state1.png)
Close-up of Figure 5 (panel d) of Zhang et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Reading the PDF.** 58 dots in Figure 3 (red 20, grey 23, blue 15) and 718 in Figure 5d: 40 in 17 groups, 38 in CCNL2 State 3.
2. **Figure 3 constants.** An unconstrained fit of dots 8–58 to their draws gives x from −11.9999 to 12.0000 (largest residual 0.00006) and y from 0.0002 to 170.0001 (0.00037). Dots 1–7 lie within 0.0001 (x) and 0.0003 (y) of round numbers and equal draws 0–6 of neither stream.
3. **Figure 5d constants.** Fitting each group of dots to its draws gives mean = exp(mu) of 3.4998, 4.9998, 1.9999, 2.0000, 4.5000, 1.5000, 2.5000, 3.9999, 2.0000, 0.5000, 3.5001, 1.0000, 1.5000, 3.0000, 1.0000, 1.0000, 3.5001, 0.8000 (ACAP3 states 1–3, then the other genes in the order above), sigma 0.6000 in all 18 groups and jitter −0.1800 to +0.1800 in all 18.
4. **Controls.** Against the first 40,000 draws, only one start position fits Figure 3 x (7), Figure 3 y (65) and ACAP3 State 1 (normal 5850); the next-best correlations are 0.574, 0.595 and 0.652. Skipping 7,441 draws instead of 7,443 gives the same values (the polar pair at 7441–7442 is rejected).
5. **Two draws without a dot of their own.** CCNL2 State 3 has 38 dots for 40 draws. Draws 22 and 39 land 0.0003 apart in x and 0.0001 in expression, and the PDF draws that spot as one darker overlap shape at the predicted position instead of two base-colour dots.
6. **Colours of the Figure 3 dots.** All 23 grey dots have |x| < 5; all 20 red dots have |x| > 5 and y ≥ 80.00; all 15 blue dots have |x| > 5 and y ≤ 53.44; none with |x| > 5 lies between.
7. **Scan of every page** (`python scan_pages.py`). 16 of 37 pages have at least 10 plotted dots; runs of 10 dots equal to the first 30,000 draws of the seed-42 uniform and normal streams occur on pages 13 and 22 only.

## Not explained

- **Figure 3 dots 1–7** (x and y). Their positions are round numbers, not draws. They may have been set by hand or by another step; this was not verified. The dot at (−9.5, 155) appears to lie beside the label "Stromal–1–M1" (read by eye).
- **Draws 116–7442.** What, if anything, used them is unknown; no other page has vector dots that match (item 7). Raster images were not examined.
- **Which module or gene each dot is.** The labels name ten dots of Figure 3; no table of the 58 modules is published, so the dot-to-module mapping was not checked.
- **How the values reached the figures.** A match does not say.

## Open checks

- The authors' script or module and expression tables would show whether the dots are measurements or generated values.
- The article names Monocle (Results 3.8) and Seurat (Methods 2.6) but not NumPy or Python; the software behind these two plots is not stated.
- No earlier version (preprint, thesis) of the article was found in a Europe PMC search by title and authors.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

## Technical notes

- **Lognormal.** `RandomState.lognormal` is `exp(mean + sigma * z)` with z from the legacy polar generator, which takes uniform doubles in pairs and keeps one spare normal. Each group's 40 normals use 20 accepted pairs; its 40 uniforms follow, so the polar pairs stay aligned. The screen labelled the y values `numpy_legacy:normal:odd` and the Figure 3 values `numpy_legacy:uniform`, seed 42.
- **Overlap shapes.** Where Figure 5d dots overlap, the PDF draws a partly covered dot and a darker lens; `extract_figure_points.py` fits a circle to each base-colour shape and ignores the lenses.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 13], x 'p13-fam1' | `np.random.seed(42)`, then `219.97146447462606 + 176.84657145402986 * np.random.random_sample(41)` | `rng(42)`, then `219.97146447462606 + 176.84657145402986 * rand(41, 1)` | 31–40 | 0 of 9 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 13], y 'p13-fam1' | `np.random.seed(42)`, then `566.7557972646144 + -199.09749428021595 * np.random.random_sample(99)` | `rng(42)`, then `566.7557972646144 + -199.09749428021595 * rand(99, 1)` | 89–98 | 1 of 8 |
| F2B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `np.random.random_sample()`, then `52.723901840846025 + -3.8061622594279156 * np.random.standard_normal(6028)` | — | 6007–6027 | 0 of 20 |
| F2B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `np.random.random_sample()`, then `121.38025824577133 + -3.8061655147285203 * np.random.standard_normal(6421)` | — | 6400–6420 | 0 of 20 |
| F2B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `np.random.random_sample()`, then `194.43360567115303 + -3.8061305134392454 * np.random.standard_normal(6878)` | — | 6857–6877 | 0 of 20 |
| F2B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `np.random.random_sample()`, then `46.911305492875165 + -3.8061361892836607 * np.random.standard_normal(5938)` | — | 5922–5937 | 0 of 15 |
| F2B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `np.random.random_sample()`, then `121.38023929282524 + -3.8061406038825294 * np.random.standard_normal(6437)` | — | 6422–6436 | 0 of 15 |
| F2B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `np.random.random_sample()`, then `81.90789269339413 + -3.80630183978516 * np.random.standard_normal(6156)` | — | 6142–6155 | 0 of 12 |
| F2B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `np.random.random_sample()`, then `116.98317997801286 + -3.806143009481537 * np.random.standard_normal(6344)` | — | 6330–6343 | 0 of 14 |
| F2B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `np.random.random_sample()`, then `49.17392368448554 + -3.80615986310469 * np.random.standard_normal(5874)` | — | 5862–5873 | 0 of 10 |
| F2B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `np.random.random_sample()`, then `87.05201799249869 + -3.806083823891279 * np.random.standard_normal(6075)` | — | 6064–6074 | 0 of 10 |
| F2B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `np.random.random_sample()`, then `228.7617020984105 + -3.8061172486492536 * np.random.standard_normal(6921)` | — | 6910–6920 | 0 of 10 |
| F2B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `np.random.random_sample()`, then `160.10537518891775 + -3.806130680421084 * np.random.standard_normal(6628)` | — | 6617–6627 | 0 of 9 |
| F2B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13106875.1/PMC13106875.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `np.random.random_sample()`, then `49.17395224135674 + -3.806172546250353 * np.random.standard_normal(5886)` | — | 5876–5885 | 0 of 8 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Human-Mutation-2026-PMC13106875-10.1155--humu--5565366-volcano-and-strip-plot-dots.csv` | the 776 dots read from the PDF (figure, panel, group, dot, drawing order, PDF and axis coordinates) |
| `extract_figure_points.py` | reads the dots and axis ticks from `sources/10.1155--humu--5565366.pdf` (PyMuPDF) and writes the CSV above |
| `replay.py` | regenerates the dots with NumPy only and compares them; writes `compare.csv` and `generated_without_dot.csv` |
| `compare.csv` | published, generated and diff of every reproduced coordinate |
| `generated_without_dot.csv` | the two Figure 5d draws without a dot of their own |
| `checks.py` | supporting observations 1–6 |
| `scan_pages.py` | supporting observation 7: scan of every page for dots equal to the stream |
| `make_overlays.py`, `overlays/` | the overlay figures |
| `requirements.txt`, `.gitignore` | dependencies; `sources/` is not committed |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python extract_figure_points.py
python replay.py
python checks.py
python scan_pages.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "This study was supported by the Hechuan District Science and Technology Program Project (Grant No. HCKJ‐2024‐068)."
