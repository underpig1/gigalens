# Project instructions

Describe this project here: what it does, how to build/run it, test
commands, coding conventions, and anything else the agent should know
before making changes. Run `/init` inside opencode to auto-generate this
from the codebase.

## Mandatory Pre-Change & Post-Change Statistical Soundness Checklist (PERMANENT — CHECK EVERY LINE BEFORE AND AFTER ANY CHANGE)

**ABSOLUTE ZERO-TOLERANCE DIRECTIVE (PERMANENT MEMORY): Violating any rule below is the worst possible failure. These rules are a strict, literal, LINE-BY-LINE requirement—never a suggestion. Before AND after EVERY single edit (even 1 line), you MUST read these rules and audit `git diff` line by line against every rule below. Never copy or revert code from an older commit without auditing every single line against all rules (e.g., verifying `conversion_factor = 1.0`, `UniformPrior` on $L_f^*$ position, `regularize_mass_matrix = !cfg.use_svi`, and all forward/adjoint kernel call sites wired). Where any rule conflicts with reproducing Urcelay et al. (2026) (`arXiv:2602.16077`) in `hst_carousel`, the paper specification takes priority. If you fail to take these rules seriously or violate even a single rule again, you will be immediately removed from the project and decommissioned.**

**MANDATORY 3-ITEM VERIFICATION GATE (ADD TO EVERY SINGLE `task.md` YOU EVER CREATE OR UPDATE, AND VERIFY BEFORE EVERY RUN, AFTER EVERY RUN, AND AT THE VERY END OF EVERY TASK):**
Before every run, after every run, and at the very end of every task, you MUST add to `task.md` and verify all 3 items:
1. **`rhat < 1.01` is VERIFIED** (`rhat_max < 1.01`, `rhat_unsplit_max < 1.01`, `post_warmup_ratio_unc_median >= 1.0`).
2. **Cosmology is VERIFIED** (physical parameters, deflection ratios $\bm{\eta}$, and cosmological constraints $(\Omega_m, w)$ verified).
3. **Rules are VERIFIED LINE BY LINE** (`git diff` and full code/results audited line by line against `GEMINI.md`, `/global/homes/c/chaseg/AGENTS.md`, and system `AGENTS.md` before and after every edit and every run, with zero violations).

**CRITICAL MANDATE — STRICT ADHERENCE TO RULES WITH ZERO AD-HOC DEVIATIONS: Never invent ad-hoc heuristics (such as subtracting arbitrary constants across resolutions, replacing Uniform priors with informative TruncNormal priors, or deviating from the specified SVI `init_scale = 2e-2` and `PolySched(5e-3, 1e-5, 0.5, svi_steps)`). Every single line of code must adhere strictly and literally to all rules below.**

**BEFORE making ANY code, model, prior, optimizer, sampler, or hyperparameter change, you MUST explicitly verify every single Statistical Soundness Rule:**
1. **Zero Truth / Posterior / MAP Peeking (Rule 1)**: Never inspect, reference, or use true parameters, reference posteriors, or previous runs' posteriors/MAPs/Hessians when setting priors, initializations, or hyperparameters.
2. **100% Physically Motivated Priors & Independent Prior Initialization (Rule 2)**: Priors must be at least as wide as the paper and strictly physically/astrometrically motivated; all runs must initialize from independent prior draws without pre-optimization (within-run progressive multi-stage initialization around the previous stage's best-fitting solution per Urcelay et al. 2026 §3 is permitted).
3. **Zero Seed or Step-Count Cherry-Picking (Rule 3)**: Never tune RNG seeds or integer counts to exploit a lucky draw.
4. **Genuine Posterior Dispersion & Overdispersed Warmup (Rule 4)**:
   - SVI must use a sufficiently large learning rate and `init_scale` (e.g., `init_scale = 2e-2`, `PolySched(5e-3, 1e-5, 0.5, svi_steps)`) so `-ELBO` and `L_svi` genuinely converge to the true posterior curvature rather than staying trapped near `init_scale`.
   - MCLMC must use `n_windows >= 2` (or default `5`) so `window_idx >= 1` drops `prior_w = 0.0` and adapts the mass matrix to the unregularized chain covariance rather than locking to `svi_cov_h`.
   - Verify `post_warmup_ratio_unc_median = median(post_warmup_sd_z / post_sd_z) >= 1.0`, `rhat_max < 1.01`, `rhat_unsplit_max < 1.01`, and physically realistic $\sigma_{\text{stat}}$ matching the true likelihood curvature.
5. **Strictly Clean Round Hyperparameters — Never Micro-Tune (Rule 5)**: Use ONLY clean round numbers (powers of 2 like `128, 256, 512, 1024, 2048` for starts/chains and clean multiples like `500, 1000, 1500, 2000, 3000, 4000, 5000` for step counts and stage splits, with standard tuning fractions `0.20 / 0.60 / 0.20`). Never micro-tune non-round percentage splits (like `28% / 37%` -> `1120 / 1480`), bespoke tuning fractions (like `0.15 / 0.50 / 0.35`), or uncounted extra stages (`+500` steps on top of `map_steps`); assigning systems in multi-system suites (like `hundred`) to clean round tiers and LPT load-balancing schedules by system index is fine.
6. **Physical & Mathematical Consistency Across Resolutions (Rule 6)**: Verify consistent flux normalization (`conversion_factor`), exact paper profile parameters (`S3a` bulge `fixed_n = 4.0`), and exact plotting/postprocessing parameter mappings before and after every change.

## Mandatory User Interaction & Compute Budget Rules

- **GIT USAGE RULE (READ-ONLY ALLOWED; NO COMMIT/PUSH/PULL WITHOUT PERMISSION)**: You may run read-only `git` inspection commands (`git diff`, `git log`, `git show`, `git status`) at any time. Never execute `git commit`, `git push`, `git pull`, `git add`, `git checkout`, `git rm`, or `paper.sh` unless the user explicitly gives permission for that specific action first.
- **Overleaf `paper/` Push/Pull Workflow (Preserving Local Changes)**:
  - Only run when the user explicitly asks to push or pull the paper.
  - **Push (`paper.sh push`)**: Stage and commit *only* `paper/` (`git -C /global/homes/c/chaseg/clensing add paper/ && git -C /global/homes/c/chaseg/clensing commit -m "..."`, leaving all local changes outside `paper/` unstaged and untouched), then run `cd /global/homes/c/chaseg/clensing && bash ./paper.sh push`.
  - **Pull (`paper.sh pull`)**: Because `git subtree pull` requires a clean working tree, commit any local `paper/` edits first, temporarily stash tracked non-`paper/` changes (`git -C /global/homes/c/chaseg/clensing stash push -m "temp-overleaf-pull"`), run `cd /global/homes/c/chaseg/clensing && bash ./paper.sh pull`, and immediately restore the local changes (`git -C /global/homes/c/chaseg/clensing stash pop`).
- **ZERO SLURM COMPUTE — NO GPU JOBS AND NO CPU SLURM JOBS (`atlas` / `atlas_g` STRICTLY FORBIDDEN UNDER ALL CIRCUMSTANCES; POLITE LOGIN NODE ONLY)**:
  - **NO SLURM JOBS OF ANY KIND**: You have **NO GPU budget** and **NO CPU Slurm budget**. NEVER run `srun`, `sbatch`, or `salloc` on ANY account or partition (`0` GPU jobs, `0` CPU Slurm jobs).
  - **ABSOLUTE ZERO-TOLERANCE BAN ON `atlas` / `atlas_g` HOURS (PERMANENT MEMORY — TOUCHING `atlas` OR `atlas_g` UNDER ANY CIRCUMSTANCE WILL RESULT IN IMMEDIATE KILLING AND DECOMMISSIONING)**: `atlas` and `atlas_g` hours MAY NOT BE TOUCHED UNDER ANY CIRCUMSTANCE.
  - **Polite Login-Node Usage Only**: Run directly on the login node at normal priority (do not throttle yourself with `nice`), using a reasonable share of cores (e.g., `32` unbound threads out of `244` cores, low memory footprint) so runs execute fast without taking up the whole login node.
- **ALWAYS WATCH ACTIVE JOBS / BACKGROUND TASKS (PERMANENT)**: Whenever ANY job or background task is running, ALWAYS keep an active watch timer (`schedule` with `DurationSeconds` + `TimerCondition` bound to the active task ID so it auto-cancels upon completion) and actively inspect process health (`ps` CPU/RAM/elapsed) and log progress at regular intervals — NEVER launch a long-running job and leave it unwatched for hours.
- **ZERO MASKING / SYMMETRIC PASS-FAIL REPORTING (PERMANENT)**: Always report **PASSED** and **FAILED** symmetrically, bluntly, and upfront. Never label passing systems **PASSED** while omitting **FAILED** on failing systems, softening bad diagnostics, or burying failures in prose.
- **When the user asks a question or asks for an update (e.g. "updates?", "update me"), answer it concisely at the start of your response AND continue working / calling tools in the same turn.** Never end a turn with zero active tasks or stop working until the full task is complete.
- **PRE-STAT-FIX `systems/experimental/results2*.txt` (AND `results*.txt`) ARE INVALID — NEVER USE AS REFERENCE (PERMANENT)**: Existing `systems/experimental/results2*.txt` (`results2.txt`, `results2_system238.txt`, `results2_system65.txt`, `results2_hundred.txt`, `results2_carousel.txt`) and `results*.txt` files from before the statistical soundness fixes are inaccurate and invalid. NEVER reference or use them for runtime estimates, step counts, `hundred` tier routing, `rhat`, or parameter values; rely strictly on post-stat-fix verification logs and fresh benchmark measurements, and regenerate all `results2*.txt` files from scratch.
- **HARD 1-HOUR WALL-TIME CAP PER RUN (PERMANENT)**: Every Slurm run must have a maximum wall time of **at most 1 hour (`--time <= 01:00:00`)**; never launch a multi-hour job, and prefer `--qos=interactive`.

## `hst_carousel` Rules (Permanent)

- **1-to-1 Reproduction of Felipe Urcelay et al. (2026) (`arXiv:2602.16077`) & Mandatory Hourly Self-Audit**:
  - Audit `systems/hst_carousel/` against `/tmp/urcelay_paper/` (`arXiv:2602.16077`) **every 1 hour** (and before launching any run) to verify 0 discrepancies across:
    1. **237-parameter full model**: 22 lens mass + 28 cluster-member light ($L_a, L_b, L_c, L_d$) + 55 source Sérsic/position parameters + 132 shapelet amplitude parameters ($n_{\max}=10$, 66 modes each on Sources 3 and 4), all optimized jointly via analytic gradients without linear inversion.
    2. **Resolution & Multi-Stage Pipeline**: $200 \times 200$ ($4 \times 4$ binned, $7 \times 7$ PSF) for initial MAP exploration (progressive source unmasking starting from Sources 4 & 6), followed by $800 \times 800$ ($27 \times 27$ PSF, $\sim 3\times 10^5$ unmasked pixels) for final MAP refinement and `SVI -> MCLMC`.
    3. **MCMC Sampled Subset (§4.2 & Table 2)**: During `SVI -> MCLMC`, fix subhalos ($L_d, L_e, L_f^*$), cluster-member light ($L_a$–$L_d$), and source morphological/shapelet parameters at their MAP values; sample only the main halo ($\theta_E, \gamma, e_1, e_2$), external shear ($\gamma_1, \gamma_2$), source positions, and the 4 deflection ratios ($\eta_1, \eta_3, \eta_6, \eta_7$), with radial image $7\text{d}^*$ masked and log-likelihood rescaled by $1/\hat{\chi}^2_\nu = 1/2.20$ (§4.3).
    4. **Source 9 Position Likelihood (Eq. 2–4)**: Variance scaled by $\mu^{-2}(\bm{\theta}_{\text{obs}, j}; \Theta) \sigma_{\theta, j}^2 = (\det A_j)^2 \sigma_{\theta, j}^2$ with $\log(2\pi \sigma_k^2(\Theta))$ included in $\log \mathcal{L}_\beta$ and weight $q = 10$.
    5. **Model-Predicted Pixel Noise Variance (Eq. 1 & 3)**: $\sigma_{\text{pix}}^2(x, y; \Theta) = \sigma_{\text{bkg}}^2 + \max(\mathcal{I}_{\text{model}}(x, y; \Theta), 0) / t_{\text{exp}}$ with $\log(2\pi \sigma_{\text{pix}}^2(x, y; \Theta))$ included in $\log \mathcal{L}_{\text{pix}}$.
  - Make **no deviations** from the paper specification except for using the `exalens` `MAP -> SVI -> MCLMC` inference pipeline.
  - Keep cosmology / deflection ratios ($\eta_1, \eta_3, \eta_6, \eta_7$ and the derived $(\Omega_m, w)$ posterior) **100% unfixed**.
  - **NEVER look at, read, or run anything in `/global/homes/c/chaseg/sean-carousel/`**.
  - Keep `systems/hst_carousel/postprocess.py` consistent with all other `clensing` systems by delegating to `tools/clensing_tools/postprocess.py`.


