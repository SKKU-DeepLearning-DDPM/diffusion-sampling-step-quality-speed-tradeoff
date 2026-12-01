# How Few Steps Are Enough?

Keep one trained DDPM fixed, replace only the sampler with DDIM, and measure the quality-speed trade-off as the number of steps drops from 1000 to 10. Fashion-MNIST, Apple M5 (MPS).

- **RQ1**: the smallest DDIM (eta = 0) step count whose mean FID is at most 1.1x the same model's DDPM-1000 FID, and the speed-up it gives
- **RQ2**: does the training noise schedule (linear vs cosine) move that point?

## Setup

```sh
uv sync
alias dsq='uv run diffusion-sampling-step-quality-speed-tradeoff'
```

- The global options `--data-root` (default `data`), `--runs` (default `runs`) and `--device` (default mps > cuda > cpu) go **before the subcommand**: `dsq --runs runs2 sweep ...`

## Run order

```sh
# 1. Data (downloads Fashion-MNIST on first run)
dsq data-stats

# 2. Train the DDPMs (30 epochs, about 45-55 min per schedule)
dsq train --schedule linear
dsq train --schedule cosine

# 3. Check for under-training: one DDPM-1000 run with seed 0 (about 27 min), then look
#    at analyze's samples/FID. If under-trained: dsq train --schedule linear --epochs 50
#    --resume, then run the same sweep again
dsq train-classifier
dsq ref-stats                       # downloads the Inception weights on first run
dsq sweep --schedule linear --ddpm --seeds 0

# 4. Main experiment, seed 0
dsq sweep --schedule linear --seeds 0
dsq sweep --schedule cosine --seeds 0

# 5. Seeds 1 and 2 after the budget check (see "Time budget")
dsq sweep --schedule linear --seeds 1 2
dsq sweep --schedule cosine --seeds 1 2

# 6. iddpm spacing: every step count starts at t=999 (ddim spacing starts at t=900 for
#    S=10, where the cosine schedule still keeps 15% of the signal)
dsq sweep --schedule linear --ddim --spacing iddpm --steps 250 100 50 20 10
dsq sweep --schedule cosine --ddim --spacing iddpm --steps 250 100 50 20 10

# 7. trailing spacing [6]: the ddim stride shifted to start at t=999 (S=10: 99, 199, ...,
#    999), which isolates the start point from the step size
dsq sweep --schedule linear --ddim --spacing trailing --steps 250 100 50 20 10
dsq sweep --schedule cosine --ddim --spacing trailing --steps 250 100 50 20 10

# 8. Comparison with [2]: quad spacing, as used for CIFAR-10 (S=1000 is shared, not rerun)
dsq sweep --schedule linear --ddim --spacing quad --steps 100 50 20 10
dsq sweep --schedule cosine --ddim --spacing quad --steps 100 50 20 10

# 9. Analysis
dsq analyze
```

- `scripts/run_experiment.sh [runs_dir]` runs all of the above in order, except the under-training check of step 3 and the budget decision (seeds 1 and 2 always run), and resumes where it stopped
- Keep the lid open: closing it puts the Mac to sleep even under `caffeinate`, and sleep inside a timed condition inflates its time

- Conditions already in `runs/results.csv` are skipped; rerun the same command to resume after an interruption
- After training further (`--resume`), the same sweep runs again for the new epoch, and analyze uses only the latest epoch per schedule
- If `--n`, the device or the classifier differ from existing results, the sweep stops instead of mixing them; move `results.csv` aside or use another `--runs`
- After retraining the classifier, rerun `ref-stats` (the sweep checks this and stops otherwise)

## Time budget

- The sampling budget is about 7 h, over 80% of it in the 1000-step conditions (DDPM, DDIM S=1000); the measured main sweep took 6.6 h, and the iddpm, trailing and quad sweeps add about 1.2 h, 1.2 h and 0.5 h
- After seed 0 for both schedules, check the time per seed:

  ```sh
  uv run python -c "import pandas as pd; r = pd.read_csv('runs/results.csv'); print(r[r.seed == 0].total_time_s.sum() / 3600, 'h per seed')"
  ```

- If (time per seed) x 2 (seeds 1 and 2) exceeds the remaining budget, keep the 1000-step conditions at seed 0 only and repeat the rest (proposal, section 7):

  ```sh
  dsq sweep --schedule linear --ddim --steps 250 100 50 20 10 --seeds 1 2
  dsq sweep --schedule cosine --ddim --steps 250 100 50 20 10 --seeds 1 2
  ```

- FID/KID computation (about a minute per condition) is not part of the measured time
- To keep timings comparable: plug in the power, run no other GPU work, and preferably run everything in one session

## Sweep options

| Option | Default | Description |
|---|---|---|
| `--ddpm` / `--ddim` | both | run only the given sampler |
| `--steps` | 1000 250 100 50 20 10 | DDIM step counts |
| `--spacing` | `ddim` | DDIM timestep selection: `ddim` official uniform stride (S=10 starts at t=900), `iddpm` Improved DDPM, evenly from 0 to 999, `quad` official quadratic ([2]'s CIFAR-10 setting, starts at t=800, repeats some timesteps for S>=50), `trailing` the `ddim` stride shifted to start at t=999 ([6], diffusers' `timestep_spacing="trailing"`) |
| `--ddpm-clip` / `--no-ddpm-clip` | clip | clip DDPM's x0 prediction to [-1, 1] (Ho et al. official code) / do not (Algorithm 2 of the paper) |
| `--ddim-clip` / `--no-ddim-clip` | clip | clip DDIM's x0 prediction to [-1, 1] (Improved DDPM official `ddim_sample`) / do not (official DDIM code) |
| `--seeds` | 0 1 2 | same seed = same x_T in every condition |
| `--n`, `--batch-size` | 5000, 500 | samples per condition, batch size |

- Proposal scope: `--spacing ddim` (main experiment) and `quad` (paper comparison). `iddpm` and `trailing` separate the schedule effect from the truncated start of `ddim`/`quad` (`trailing` keeps the `ddim` step size, so only the start point differs); `--no-ddpm-clip` and `--no-ddim-clip` are optional extras
- Without DDIM clipping the cosine schedule breaks: its alphas_cumprod at t=999 is 2.4e-9, so one step from t=999 multiplies the eps error by about 20000 (FID ~230 at S=1000)
- `quad` starts at t=800, where the cosine schedule keeps 30% of the signal; starting there from pure noise breaks cosine samples at every S

## Reading the results (`runs/analysis/`)

- **RQ1**: in `rq.json`, the `fid_inception` entries with `spacing: "ddim"`: `min_steps`, `speedup` (ratio of median measured times over seeds), `nfe_ratio`, `seeds_passing`
- **RQ2**: compare `min_steps` and `per_steps` of linear vs cosine in the same entries
- **Secondary metric**: the `fid_classifier` entries (complements Inception FID, which upsamples 28x28 images to 299)
- **Paper comparison**: the `<schedule>/quad` and `ddim_paper_cifar10` columns of `relative_fid_vs_*.csv`

| File | Contents |
|---|---|
| `summary.csv` | per condition, seed mean and std of FID/KID (Inception, classifier) and time per image |
| `rq.json` | per (schedule, spacing), smallest step count under the 1.1x threshold, speed-up, per-seed pass count |
| `relative_fid_vs_ddim1000.csv` | FID(S) / FID(DDIM S=1000) |
| `relative_fid_vs_ddpm1000.csv` | FID(S) / FID(DDPM-1000); the paper column uses its DDPM FID of 3.17 |
| `quality_vs_nfe.png`, `quality_vs_time.png` | quality-speed curves (log axes; time = median over seeds) |
| `samples_<schedule>.png` | samples per condition from the same x_T |
| `failures_*.png` | samples with the lowest classifier confidence |
| `diagnostics.csv` | per condition and seed: pixel MSE to DDIM S=1000 from the same x_T, class TV distance from uniform, mean classifier confidence, predicted class fractions (DDPM adds fresh noise every step, so its MSE is that of unrelated images) |
| `notes.txt` | conditions left out of the analysis, unequal seed counts and other caveats |

- `analyze --ratio 1.2`: use a threshold other than 1.1x
- `analyze --no-ddpm-clip`: use the unclipped DDPM as the baseline
- `analyze --no-ddim-clip`: analyze the unclipped DDIM runs

## Configuration

- UNet with 2.03M params (28 -> 14 -> 7, attention at 7x7), epsilon prediction, T = 1000 (the proposal states 2.04M)
- linear beta 1e-4 to 0.02 / cosine s = 0.008; schedules computed in float64
- Adam lr 2e-4, batch 128, grad clip 1.0, EMA 0.999 (sampling uses the EMA weights)
- Data: train 60k -> 55k / 5k (val, fixed seed); test 10k only as the FID/KID reference; [-1, 1]; no augmentation
- DDPM: Ho et al. official sampler (clipped x0 + posterior mean, variance beta_t). DDIM: eta = 0, clipped x0 with eps recomputed from it (Improved DDPM official code)
- FID: pytorch-fid Inception pool3 (resized to 299, 3 channels) and the classifier's penultimate features. KID: unbiased MMD, cubic kernel, 100 subsets of 1000
- Timing: only the sampling loop at batch 500 (excludes drawing x_T and CPU/GPU copies; warm-up at the start of each sweep; synchronized before and after)

## Development

```sh
uv run pytest
uv run ruff check src tests && uv run ruff format src tests
```

## References

1. J. Ho, A. Jain, P. Abbeel, "Denoising diffusion probabilistic models," NeurIPS 2020.
2. J. Song, C. Meng, S. Ermon, "Denoising diffusion implicit models," ICLR 2021.
3. A. Q. Nichol, P. Dhariwal, "Improved denoising diffusion probabilistic models," ICML 2021.
4. M. Heusel et al., "GANs trained by a two time-scale update rule converge to a local Nash equilibrium," NeurIPS 2017.
5. M. Bińkowski et al., "Demystifying MMD GANs," ICLR 2018.
6. S. Lin, B. Liu, J. Li, X. Yang, "Common diffusion noise schedules and sample steps are flawed," WACV 2024.
