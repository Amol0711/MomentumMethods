# Look-ahead momentum methods

**Sharp Step-Size Limits for Current-Iterate Lyapunov Certificates in Look-Ahead Momentum Methods**

Amol Yerudkar, Zicong Xia, Jiahao Wu, Rachit Mehra, and Navdeep Singh  
Corresponding author — Jiahao Wu (<wujiahao@jhc.edu.cn>)

[Computational supplement (PDF)](SICON_Momentum_Computational_Supplement.pdf)

## Reproduce the results

Use Python 3.12 and the standard library. From the directory containing both Python files, run

~~~sh
python3 -B reproduce.py
~~~

The program recomputes the experiments and prints the results for Tables S1–S5. It calls `certificates.py` for the exact matrix calculations. The scripts store the numerical benchmarks and checksums for the plotted coordinates. No network access, external data, solver or random seed is required.

The command writes no files. A failed check returns a nonzero exit code. A successful run ends with

~~~text
PASS   347 base runs, 344 distinct configurations, 114,095 states and 285 matched runs.
~~~

## Generate the nine CSV files

**All nine CSV files listed below are generated on demand.** The four-file repository package contains no CSV files. The default command above runs the checks without saving data.

To run the checks and save all nine CSV files in a new directory named `results`, run

~~~sh
python3 -B reproduce.py --out results
~~~

If `results` already exists, choose a different directory name after `--out`. The program leaves existing directories untouched.

## Locate a result

| Manuscript or supplement | What to inspect | CSV files |
|---|---|---|
| Figures 1–2 and Section 9.3 | Standard-step threshold, current and query step limits, and the missed fraction in percent | `figure2.csv` |
| Figure 3(b), Section 9.2 and Table S2(a) | Limiting increment $1/40$ in the console and finite storage ratios for R048, R104 and R160 | `witnesses.csv`, `ramp.csv` |
| Table S1 and Figure S1 | Terminal gaps, peak indices and query storage for R105–R107 | `ramp.csv`, `traces.csv` |
| Table S3 | Minimum observed contraction slopes for R108–R112 | `ramp.csv` |
| Table S4 and Figure S2 | Matched sweeps for both objectives and the quadratic stability threshold | `matched.csv`, `traces.csv` |
| Figure S3(a) | Reflection at the query boundary and the two adjacent steps for Q107–Q109 | `quadratic.csv`, `traces.csv` |
| Table S5 and Figure S3(b) | 320-step runs and matched horizons for Q056, Q115 and Q174 | `quadratic.csv`, `matched.csv`, `profiles.csv`, `traces.csv` |
| Figure 4 and Figure S4(a) | Period-four orbit, query points and projections onto the square | `four_cycle.csv` |
| Figure S4(b) | Square objective and diagonal quadratic over 64 updates | `four_cycle.csv`, `quadratic_pair.csv`, `traces.csv` |

Table S2(b) gives the exact storage coefficients and interpolation parameters for the three runs in Table S2(a). The exact checks on pages S2–S3 run in memory. They verify 33 leading principal minors at three finite condition numbers, the signs of 61 polynomial minors over the stated interval and the rank-two example in (6.5). At $\kappa=100$, the original query residuals for R054 and R055 have negative determinants. The checks verify positivity after adding the interpolation inequality on page S3.

## Read the exported data

- **Run identifiers.** Page S6 specifies the run order. R048, R104 and R160 repeat R022, R078 and R134 with additional energy measurements. The 285 matched runs comprise 282 sweeps and three boundary cases.
- **States and energies.** Each base run starts from $(x_0,x_{-1})$ and records states $j=0,\ldots,N$. Only the gradient at the query enters the update. An empty energy field indicates an omitted diagnostic. For Table S2(a), use `current_first` and `current_max` in `witnesses.csv` for the finite storage $V_{\rm c}$. The `E_current` column in `ramp.csv` refers to (5.4) and is empty for those three runs.
- **Matched horizons.** The normalized gap is $F_j/B_0$, with $B_0$ computed separately for each run. In `matched.csv`, `M` is the largest normalized gap over $9N/10\le j\le N$. The column `tail_max_at` gives its first attaining index. The base ID fixes the parameters and initial pair. Only the horizon changes.
- **Parameters.** The tokens `transition`, `K0`, `Kf` and `Kq` denote $2-\sqrt{2}$, $(2\theta-1)/\theta^2$, $(4\theta-2)/\theta^3$ and $4/(1+2\theta)$. In `figure2.csv`, F, Q and R identify the first formula, quartic root and radical in Theorem 2.1. Adjacent branches share their endpoints.
- **Precision.** Scalar runs use 60 and 90 decimal digits. The exports report the 60-digit results to 20 significant digits. Five last-digit differences in Q031 and Q149 arise at exact rounding ties, checked using $x_j=(-1/2)^j$. All matched summaries and profiles agree at the export precision. The planar runs and Table S2 use exact fractions. Planar CSVs retain the fractions. Table S2(a) ratios are rounded only for output. Use `decimal.Decimal` for decimal fields and `fractions.Fraction` for rational strings.

## Check the figures

The program compares recomputed coordinates with SHA-256 digests of the LaTeX source data. Figure 2 uses 249 samples at 15 decimal places. The 7,315 points in `traces.csv` cover Figures S1–S3 and S4(b), in panel and curve order. The program maps them to plotting coordinates and checks the paths to four decimal places in points. For the closed orbit in Figure S4(a), use rows $j=0,\ldots,4$ of `four_cycle.csv`.
