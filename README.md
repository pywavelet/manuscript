<p align="center">
<a href="https://github.com/showyourwork/showyourwork">
<img width = "450" src="https://raw.githubusercontent.com/showyourwork/.github/main/images/showyourwork.png" alt="showyourwork"/>
</a>
<br>
<br>
<a href="https://github.com/pywavelet/manuscript/actions/workflows/build.yml">
<img src="https://github.com/pywavelet/manuscript/actions/workflows/build.yml/badge.svg?branch=main" alt="Article status"/>
</a>
<a href="https://github.com/pywavelet/manuscript/raw/main-pdf/arxiv.tar.gz">
<img src="https://img.shields.io/badge/article-tarball-blue.svg?style=flat" alt="Article tarball"/>
</a>
<a href="https://github.com/pywavelet/manuscript/raw/main-pdf/ms.pdf">
<img src="https://img.shields.io/badge/download-pdf-blue.svg?style=flat" alt="Download the PDF"/>
</a>
<a href="https://mozilla.github.io/pdf.js/web/viewer.html?file=https%3A%2F%2Fraw.githubusercontent.com%2Fpywavelet%2Fmanuscript%2Fmain-pdf%2Fms.pdf">
<img src="https://img.shields.io/badge/view-pdf-blue.svg?style=flat" alt="Read with PDF.js"/>
</a>
</p>

# An explicit and differentiable Wilson–Daubechies–Meyer transform for gravitational-wave data analysis

Avi Vajpeyi, Giorgio Mentasti, Quentin Baghi, Ollie Burke and Lorenzo Speri

[Preprint](https://arxiv.org/abs/2606.20269) · [Software v1.0.0](https://doi.org/10.5281/zenodo.25504452) · [Study data and scripts](https://doi.org/10.5281/zenodo.25551390)

## Build the article

Clone this repository with Git so that [showyourwork](https://show-your.work/)
can link the first-page stamp to the source commit. Run these commands
from the repository root with conda available.

```bash
conda env create -n wdm-paper -f environment.yml
conda activate wdm-paper
python -m pip install 'snakemake==9.27.1' 'showyourwork @ git+https://github.com/showyourwork/showyourwork.git@b1c274b351852c21db3fc8bfff0132b330f7b1a8'
showyourwork build --no-conda --cores 2 --forceall
```

The output is `ms.pdf`. The article source is [src/tex/ms.tex](src/tex/ms.tex).
The Snakefile copies the seven PDFs from [figures](figures) into the build
so compiling the paper requires no GPU or posterior sampling.

## Reproduce the figures

For Figures 1–3, use a separate environment with Python 3.13, NumPy 2.4.4,
SciPy 1.17.1 and Matplotlib 3.10.8. With a clean checkout of
[wdm-transform v1.0.0](https://github.com/pywavelet/wdm_transform/tree/v1.0.0)
alongside this repository, run the following from this repository's root.

```bash
export PYTHONPATH=../wdm_transform/src
export MPLBACKEND=Agg SOURCE_DATE_EPOCH=0
python src/scripts/figures.py
python src/scripts/gram.py
```

For Figures 4–7, download [the study archive](https://zenodo.org/records/25551390)
and follow its README. The [timing scripts](https://github.com/pywavelet/wdm_transform/tree/tdi15-studies/docs/studies/timings)
use the recorded CPU and GPU measurements. The [LISA plotting script](https://github.com/pywavelet/wdm_transform/blob/tdi15-studies/docs/studies/lisa/manuscript_figures.py)
uses seed 9 for the example and all 100 posterior files for the PP plot.
