# Mean and median aggregation of interpolating ensembles under heavy-tailed label noise

Code and raw results for the paper

> E. Pintelas. *Mean and median aggregation of interpolating ensembles under heavy-tailed label noise.* Submitted to
> Machine Learning, 2026.

Every number, table and figure in the paper and in its Supplementary Information can be regenerated from this
repository. The script `code/check_paper_numbers.py` recomputes all 67 quantitative claims of the text from the
raw results and reports PASS or FAIL for each.

## Contents

| Folder | Content |
|---|---|
| `code/liquid.py` | stable sampler (Chambers–Mallows–Stuck), power sums Λ_p, entropy, Poisson–Dirichlet constants, weighted quantiles |
| `code/ensembles.py` | copy-index matrices of label-independent ensembles: totally randomized forests, subsampled 1-NN, random-metric 1-NN |
| `code/e1_exactness.py` | checks of exact identities: 1-stable centring, entropic drift, exact law of the noise part (Supplementary Information, Figure S1) |
| `code/e2_ensemble_size.py` | ensemble-size laws for five ensembles (Figures 1(b) and 4) |
| `code/e3_rates.py` | rates with the subsampling rate chosen by an oracle over a grid (Supplementary Information, Section S6; not used as primary results) |
| `code/e4_poisson_dirichlet.py` | Shepard weights and PD(d/κ,0), thresholds ακ = d, classification limits, intrinsic dimension (Table 2, Figure 2, Figure S1(d)) |
| `code/e5_quantized.py` | random binary-code networks; not used in the current version of the paper (see provenance below) |
| `code/e5b_mlp.py` | trained 4-bit, 8-bit and full-precision ReLU network ensembles (Supplementary Information, Section S5.2) |
| `code/e6_realdata.py` | injected-noise benchmarks with CART forests, and the online news data (Section 6.5, Figure 6) |
| `code/e7_realdesign.py` | theory-specific tests on six real covariate designs, with a finite-variance control (Section 6.4, Figure 5) |
| `code/e8_rates_doa_lepski.py` | rates at the theoretical schedules for nine noise laws and the adaptive rule (Section 6.2, Table 3, Figure 3) |
| `code/e9_pd_general_noise.py` | the Poisson–Dirichlet limit law under general noise (Section 6.1, Figure 2(b)) |
| `code/make_table2.py` | Table 3 from the raw results; also writes `code/table2.tex` (file name kept from an earlier version) |
| `code/make_figures.py` | all figures, written to `figures/` |
| `code/check_paper_numbers.py` | recomputes every number quoted in the paper and the supplement |
| `code/reproduce_all.py` | runs everything above in order |
| `code/pilots/` | exploratory runs made before the final experiments; none of their outputs is used in the paper |
| `results/` | frozen raw results (JSON) and console logs of the runs used in the paper |
| `figures/` | the published figures, as produced by `make_figures.py` from `results/` |

## Reproducing the paper

```
pip install -r requirements.txt
cd code
python check_paper_numbers.py     # checks the frozen results: 67/67 claims pass
                                  # (add --tex PATH/TO/main.tex to check Table 3 in the paper source)
python make_figures.py            # regenerates the figures from the frozen results (byte-identical)
python reproduce_all.py           # reruns every experiment from scratch, then the table, the figures and the checks
```

`reproduce_all.py` overwrites `results/`, `figures/` and `code/table2.tex`. A full run takes about three hours on
one workstation (NVIDIA RTX 3070 with 8 GB, 32 GB RAM). `e4_poisson_dirichlet.py`, `e5_quantized.py` and
`e5b_mlp.py` need a CUDA GPU; the other scripts run on the CPU. `e6_realdata.py` and `e7_realdesign.py` download
six small data sets from OpenML and one from scikit-learn into `data/` (about 30 MB) on their first run.

Software used for the published results: Python 3.13, NumPy 2.3, SciPy 1.16, scikit-learn 1.8, PyTorch 2.7
(CUDA 11.8), matplotlib.

## Determinism and provenance

- All random numbers come from seeded generators (`numpy.random.default_rng(seed)`, `torch.manual_seed`), and
  forests use fixed `random_state` values. CPU experiments (E1–E3, E6–E9) are deterministic. GPU experiments
  (E4, E5, E5b) may differ from the frozen results in low-order digits because of non-deterministic
  floating-point reductions on the GPU. The checks in `check_paper_numbers.py` refer to the frozen results in
  `results/`.
- `e7_realdesign.py` reads the weights of every tree off its leaves. In rare leaves scikit-learn stops splitting
  before the leaf holds a single distinct training point (fewer than 10 leaves in a million); there the tree
  averages, which keeps the forest a label-independent nonnegative smoother, and the weights are exact.
- `e8_rates_doa_lepski.py` was first run for all nine noise laws. The Student law with 3 degrees of freedom was
  then rerun with `python e8_rates_doa_lepski.py only=student_a3.0`, after the schedule of the mean aggregate for
  finite-variance noise was corrected to the Gaussian schedule; the rerun replaced only those entries.
- `e5_quantized.py` (random binary-code networks with a Hamming read-out, which are random-feature
  nearest-neighbour rules) and its results are kept for completeness but are not used in the current version of
  the paper. Its key `"mlp"` holds a superseded first attempt at trained networks, replaced by `e5b_mlp.py`.
- `e6_realdata.py` also tries the OpenML abalone data set. With the current pandas version its categorical
  column cannot be converted by the script, so the data set is skipped (see `results/e6_log.txt`).
- The figures in `figures/` were produced by the current `make_figures.py`. PDF metadata dates are disabled, so
  re-running the script gives byte-identical files.

## License

MIT (see `LICENSE`).
