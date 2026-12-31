[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25555581.svg)](https://doi.org/10.5281/zenodo.25555581)

# Rational Fourier series on the real line: code

Code for the article

> David Figueiras-Garcia, *Rational Fourier series on the real line* (2026).

It holds a small reference implementation of the algorithms of the article and the scripts that
compute and check every number, table and figure in it.

## Quick start

    pip install -r requirements.txt
    cd code
    python3 check_paper.py        # checks every formula and number; ends with "all 260 checks passed"
    python3 paper_numbers.py      # prints the numbers of the tables, captions and exercises
    python3 make_figures.py       # draws Figures 1–5 into ../figures

The scripts take no options and need no data files, no network access and no LaTeX. Each runs in
a few seconds. They need Python 3.10 or later.

## Contents

| Path | What it is |
|---|---|
| [`code/rfb.py`](code/rfb.py) | Reference implementation: the basis functions φ_n, ψ_n, γ_n (§2) and ρ_n, Φ_k (§5), the closed-form coefficients of §3, the mapped FFT of §4 and the FFT Hilbert transform of §5.4. |
| [`code/check_paper.py`](code/check_paper.py) | Checks the formulas, the numbers and the numerical exercise answers of the article (260 checks). |
| [`code/paper_numbers.py`](code/paper_numbers.py) | Computes the numbers in the text that are not closed forms: Tables 1 and 2, Remark 3.3, the captions of Figures 3 and 4, Exercises 5 and 10. |
| [`code/make_figures.py`](code/make_figures.py) | Draws Figures 1–5. |
| [`outputs/`](outputs) | What [`check_paper.py`](code/check_paper.py) and [`paper_numbers.py`](code/paper_numbers.py) printed when the article was prepared: [`check_paper.txt`](outputs/check_paper.txt), [`paper_numbers.txt`](outputs/paper_numbers.txt). |
| [`figures/`](figures) | The figures as they appear in the article: [`basis.pdf`](figures/basis.pdf) (Figure 1), [`decay.pdf`](figures/decay.pdf) (Figure 2), [`arctan_heaviside.pdf`](figures/arctan_heaviside.pdf) (Figure 3), [`trig.pdf`](figures/trig.pdf) (Figure 4), [`fft.pdf`](figures/fft.pdf) (Figure 5). |

Section, equation, theorem, table, figure and exercise numbers in the scripts and in their output
are those of the article.

## What to expect

**[`check_paper.py`](code/check_paper.py)** prints one line for each check, `[PASS]` or `[FAIL]`, with the place in the
article that it checks, for example

    [PASS] Sec. 5.3: distance from Phi_1 to the integrable functions of R_2 = sqrt(pi/(2(n+1))): max |diff| 1.11e-16

The last line reads `all 260 checks passed`, and the exit status is 0. If a check fails, the
failed checks are listed at the end and the exit status is 1.

**[`paper_numbers.py`](code/paper_numbers.py)** prints the numbers quoted in the article, under headings that name the
table, remark, caption or exercise.

**[`make_figures.py`](code/make_figures.py)** rewrites the five files of [`figures/`](figures). Each is 5.125 in wide, the
text width of the article, and no line in it is thinner than 1 pt.

To compare a run with the expected output:

    python3 check_paper.py | diff - ../outputs/check_paper.txt
    python3 paper_numbers.py | diff - ../outputs/paper_numbers.txt
    git status --short ../figures        # after make_figures.py: no output means identical files

On the first set of versions listed below these show no difference. On another machine or with
other versions, differences at the level of roundoff are normal: the last digits of a `max |diff|`,
or of a printed error near 1e-16, can change; the figure files can differ in their bytes, and a
tick or a label can differ.
What matters is that every check says `PASS`, that the numbers of [`paper_numbers.py`](code/paper_numbers.py) agree to
the digits quoted in the article, and that the figures show the same curves.

Tested in December 2026 with Python 3.13.18, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2 and
mpmath 1.4.1 (what `pip install -r requirements.txt` then installed), and with Python 3.10.20 and
numpy 2.0.2, scipy 1.13.1, matplotlib 3.9.0 and mpmath 1.3.0, the oldest versions that the
requirements allow. With the oldest versions all 260 checks pass, one roundoff-level line of each
output differs in its last digits, and matplotlib chooses some axis ticks differently.

## Using the implementation

    import numpy as np
    from rfb import mapped_fft, evaluate, hilbert_fft

    f = lambda x: np.exp(-x**2)
    x = np.linspace(-5, 5, 11)

    c = mapped_fft(f, 64)                  # c(n): coefficient on gamma_n, from 64 samples (§4.1)
    S = evaluate(c, 24, x).real            # partial sum with |n| <= 24
    print(np.max(np.abs(S - f(x))))

    Hf = hilbert_fft(f, 64, x).real        # Hilbert transform of f at the points x (§5.4)

## Versions

Every release of this repository is archived on Zenodo; the DOI
[10.5281/zenodo.25555581](https://doi.org/10.5281/zenodo.25555581) lists them all and leads to the
latest. The article cites one release by its own DOI. Release v1.0.0 went with the first version
of the manuscript (December 22, 2026). Later releases follow the article as submitted: they check
the material added since, and draw the same curves with thicker lines.

## Generative AI

As the article declares, generative AI tools were used in the preparation of this work, these
scripts included. The author assumes responsibility for all content.

## Licence and citation

MIT licence ([`LICENSE`](LICENSE)). If you use this code, please cite the article and this repository
([`CITATION.cff`](CITATION.cff)).
