# perturb-doubletake

**Do perturbation models compose under their own output?**

GenAI in Biomedicine course project, CMU, Fall 2026
Shreyan Nalwad (`snalwad`) · Sri Datta Bandreddi (`sbandred`)

This README is the shared source of truth for the project: context, decisions, data, and the task list. Both of us update it. Technical setup and commands live in [docs/RUNBOOK.md](docs/RUNBOOK.md).

---

## Status

*Update this block whenever something changes.*

- **Last updated:** 2026-11-23 by Datta
- **Next deadline:** Final report + presentation, Dec 3
- **Phase:** Final-report sprint. TASKS steps 0-11 done on 4 H100s: GEARS rollout (both splits), scGPT (3 training seeds x 5 split seeds), CPA (8b), stability, drift, Part B. Part C not run (gate not met). Final report not started
- **Blockers:** None. Branch `datta/final-analysis` holds all post-midterm results; review before merging to main. GEARS has no torch seed; 3 training seeds per split now reported, see Log

---

## The project in brief

- Perturbation models (GEARS, scGPT, State) predict the expression profile after a genetic perturbation: control cell in, perturbed profile out
- Their input and output live in the same space, so a prediction can be fed back in and perturbed again: `predict(predict(x, A), B)`
- No published work checks whether doing that gives anything coherent
- **Our question:** do these models carry a reusable cell state, or are they one-step predictors?
- **Test:** train on single perturbations only, hold out every double, and compare
  - the model's joint prediction for A+B
  - its sequential rollout, A then B
  - simple baselines, mainly addition: control + effect of A + effect of B
- **Motivation, not the goal:** a virtual cell world model (Xing & Song, *Cell* 2026, "A world model of the virtual cell") would need exactly this property. We test whether a precondition holds; we are not building a virtual cell
- **Known starting point:** Ahlmann-Eltze et al. (*Nat Methods* 2025) showed deep models lose to the additive baseline on Norman doubles. They only tested the joint prediction. Nobody has fed outputs back in

---

## Key decisions

*Add new decisions at the bottom with a date.*

- **Dataset:** Norman et al. 2019, the GEARS-processed version. It is the only public set with double perturbations plus all their singles
- **Strict split:** all singles train, all doubles test. Not GEARS's default split, which puts some doubles in training
- **Split-half cells (reviewer point 3):** each condition's cells are split randomly into two halves
  - Half 1 is for measurement only: non-additivity (eta) and DEG selection
  - Half 2 is for everything else: baseline inputs, model inputs, scoring targets
  - Reason: the noise that puts a pair in a "highly non-additive" group must not also be in the target it is scored on
- **Uncertainty:** bootstrap over perturbation pairs, never over cells
- **Two rollout arms (reviewer point 1):** Norman keeps guide A active the whole time, and neither arm matches that exactly, so we report both
  - `carried`: second step gets label B only; A survives only through the predicted state
  - `restated`: second step gets label A+B
- **Order and saturation are consistency checks only.** Norman measures joint perturbations, so it cannot validate application order or repeated activation biologically
- **Gate before adding any model (reviewer point 2):** it must pass a full input → output → input example (`scripts/roundtrip_check.py`)
- **Models:**
  - GEARS is the anchor, trained two ways (reviewer point 4)
    - standard split: diagnostic, how good is it as intended?
    - strict split: our experiment
  - scGPT is second, only after it passes the round-trip gate
  - Geneformer is out: its perturbation output is an embedding shift with no expression decoder
  - State and CPA are out for time
- **2026-11-02:** Calendar is 4.5 weeks, not 8. Experiment 3 (ComboSciPlex, Replogle) is cut
- **2026-11-03:** Midterm scope set to baselines, eta reliability, and GEARS joint prediction
- **2026-11-06:** GEARS's prediction ignores its input cell (out = x + g(pert)), so its rollout is additive by construction and it cannot test composition. scGPT is now required, not optional, and comes off the cut list. scGPT fine-tuning on the strict split is under way
- **2026-11-04:** GEARS drops conditions whose genes are not in its GO graph (RHOXF2BB, KIAA1804, IER5L). GEARS is scored on the 128 doubles it can perturb (strict) and the nulls are compared on the same pairs; nulls alone still use all 131

---

## Data and resources

**Data** (none of it goes in git; everything under `data/` is ignored)

- **Norman, GEARS-processed** (use this one):
  - https://dataverse.harvard.edu/api/access/datafile/6154020
  - Zip; unpack so you get `data/gears/norman/perturb_processed.h5ad`
- **GEARS gene–GO graph** (required by GEARS):
  - https://dataverse.harvard.edu/api/access/datafile/6153417
  - Save as `data/gears/gene2go_all.pkl`
- **GEARS perturbation gene list** (required by GEARS):
  - https://dataverse.harvard.edu/api/access/datafile/6934320
  - Save as `data/gears/essential_all_data_pert_genes.pkl`
- **Easiest route:** GEARS fetches all three itself:
  ```bash
  python -c "from gears import PertData; PertData('data/gears').load(data_name='norman')"
  ```
- **Backup only:** scPerturb Norman, https://zenodo.org/records/13350497, file `NormanWeissman2019_filtered.h5ad` (699 MB). It has a different gene set, so do not mix it with the GEARS file
- **Raw, not needed:** GEO GSE133344
- **Sanity check after download:** `run_baselines.py` prints the dataset size first. It should be close to 105 singles and 131 doubles. If not, the condition labels were parsed wrong
- **Check we have the same data:** both machines should give exactly 91,205 cells, 5,045 genes, 105 singles, 131 doubles:
  ```bash
  python -c "import sys; sys.path.insert(0,'src'); from rolloutprobe.data import load_h5ad; d=load_h5ad('data/gears/norman/perturb_processed.h5ad'); print(d.n_cells,'cells', len(d.genes),'genes', len(d.singles()),'singles', len(d.doubles()),'doubles')"
  ```
  And the files should match these SHA-256 checksums (`shasum -a 256 <file>`):
  ```
  23ffb0fac6a847ff927cf7509d80d85052bfefbfb97610786a2dafaaefa0b6a0  data/gears/norman/perturb_processed.h5ad
  e0cdc85330b468c0b99fa4929f18c411124bca60a88153566ad1dd858d73a806  data/gears/norman/go.csv
  f145c5e84a53048d87942a417d870a4f2d8db50200b96e492b358c13aba8c771  data/gears/gene2go_all.pkl
  46c3dfe354d8ad5c0da22c69f3d0ca451987b1a61ed9d984279b22b9565ff8d7  data/gears/essential_all_data_pert_genes.pkl
  ```
  The two `.pkl` files are only needed for GEARS training; the baselines need just the `.h5ad`

**Software**

- GEARS: https://github.com/snap-stanford/GEARS (`pip install cell-gears`)
- PyTorch: https://pytorch.org/get-started/locally/ (match the cluster's CUDA)
- PyTorch Geometric: https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html (install after torch)
- scGPT, after the midterm: https://github.com/bowang-lab/scGPT (whole-human checkpoint, see "Pretrained scGPT Model Zoo" in its README)
- Use a fresh conda env with Python 3.10 or 3.11. GEARS pins numpy 1.26.4, scanpy 1.10.2, scipy 1.14.1

**Papers**

- Norman et al. 2019, *Science*: https://doi.org/10.1126/science.aax4438
- Ahlmann-Eltze et al. 2025, *Nature Methods*: https://doi.org/10.1038/s41592-025-02772-6
- GEARS, Roohani et al. 2024, *Nature Biotechnology*: https://doi.org/10.1038/s41587-023-01905-6
- scGPT, Cui et al. 2024, *Nature Methods*: https://doi.org/10.1038/s41592-024-02201-0
- "A world model of the virtual cell", Xing & Song 2026, *Cell* 189(19) (motivation)

---

## Getting started (for either of us, on a new machine)

```bash
git clone https://github.com/Shreyan-A0I/perturb-doubletake.git
cd perturb-doubletake
conda create -n doubletake python=3.11 -y && conda activate doubletake
pip install -r requirements.txt
pytest -q                          # 6 tests on synthetic data, ~10 s, no download needed
# GPU work only: install torch, torch_geometric, cell-gears (links above)
# then get the data (see "Data and resources")
```

- No data yet? Run the full pipeline on synthetic data:
  ```bash
  python scripts/make_synthetic.py
  python scripts/run_baselines.py --data data/synthetic/norman_like.h5ad --out results/synthetic
  python scripts/make_figures.py --results results/synthetic --out figures/synthetic
  ```
- Figures can be built before any model runs: `python scripts/make_figures.py --fake --out figures/fake`

---

## Task checklist

Owner tags: **[S]** Shreyan, **[D]** Datta, **[S+D]** both. Tick items as you finish them and put your initials and the date beside each tick.

Step-by-step version of the setup and results items, with commands and expected output: [docs/TASKS.md](docs/TASKS.md).

### Setup

- [ ] [S] Repo created and scaffold pushed
- [ ] [S] Add Datta as a collaborator on GitHub (needs his GitHub username)
- [x] [S+D] Each of us clones the repo, runs `pytest -q`, and gets 6 passed (D 2026-11-04; on the oc3 H100 env)
- [x] [S] GPU environment: torch + torch_geometric + cell-gears installed (D for S 2026-11-04: uv venv, torch 2.14.1+cu126, PyG 2.8.1, cell-gears 0.1.2; numpy 1.26.4, scipy 1.14.1, scanpy 1.10.2 pinned, newer scipy breaks GEARS)
- [x] [S] Norman downloaded to `data/gears/`; file path shared with Datta (D 2026-11-04, oc3, plus both .pkl files; all checksums match)
- [x] [D] Norman copied to Datta's machine; counts check out (~105 singles, ~131 doubles) (D 2026-11-04: 91205 cells, 5045 genes, 105 singles, 131 doubles; checksums match)

### Midterm sprint (due Nov 6)

**Results**

- [x] [D] `run_baselines.py` on Norman: null hierarchy + eta reliability (D 2026-11-04)
- [x] [D] `make_figures.py`: Fig 1 (eta reliability), Fig 2 (null hierarchy), Fig 3 (additive error vs eta) (D 2026-11-04)
- [x] [S] Train GEARS, standard split (`train_gears.py --split standard`) (D for S 2026-11-04, seed 1, 20 epochs)
- [x] [S] Train GEARS, strict split (`train_gears.py --split strict`) (D for S 2026-11-04, seed 1, 20 epochs; needs the GO-graph fix, da61e8e)
- [x] [S] `run_model.py --joint-only` for both GEARS models; rerun `make_figures.py` (D for S 2026-11-04)
- [x] [S] Stretch: `roundtrip_check.py` on strict GEARS, a single example is enough (D for S 2026-11-04: PASS, but structural; see Log)

**Report sections**

- [ ] [S] Introduction / motivation: from the proposal, plus the reviewer changes (drafted D 2026-11-04; check against proposal wording)
- [ ] [D] Related work: the papers that differ least from ours, and exactly how (drafted D 2026-11-04; citations to verify)
- [ ] [S] Methodology: research questions, strict split, split-half design, rollout arms, round-trip gate (drafted D 2026-11-04)
- [ ] [D] Experiments: preliminary results (Figs 1–3, null table, GEARS joint numbers) (drafted D 2026-11-04, GEARS rows filled)
- [ ] [D] Analysis: what the eta reliability and the additive-error trend tell us (drafted D 2026-11-04)
- [ ] [S+D] Timeline for remaining work (see below)
- [ ] [S+D] Limitations
- [ ] [S+D] Proofread; submit

### After the midterm

- [x] [S] Full rollout on GEARS strict: both arms, both orders, measured-input control (`run_model.py` without `--joint-only`) (D for S 2026-11-23, retrained model)
- [x] [S] GEARS standard-split rollout as the diagnostic comparison (D for S 2026-11-23)
- [x] [S] scGPT: wrapper adapter, then round-trip gate. Only if it passes: joint + rollout (D for S 2026-11-23: 3 training seeds x 5 split seeds; round-trip is a diagnostic per TASKS)
- [x] [S] CPA: env, train, A1-A3 and Part B (TASKS 8b) (D for S 2026-11-23)
- [x] [S] Part B diagnostic on scGPT (TASKS 11) (D for S 2026-11-23). Part C not run: gate not met
- [x] [D] Rollout analysis: advantage over additive vs eta (slope + CI), order dependence vs eta, arm comparison (D 2026-11-23)
- [x] [D] Stability: saturation ratio, drift from real cells over k = 1..10 steps (D 2026-11-23, GEARS and scGPT s1)
- [x] [S] Nov 15: scGPT A2 and A3 reported (D for S 2026-11-23, late; see Log)
- [x] [S+D] Draft figures for final report by Nov 22 (D 2026-11-23: figs 1-4 regenerated with all models)
- [ ] [S+D] Final report + presentation (last class Dec 3)

### Cut order if time runs short

1. Discriminator-based drift metric
2. Five split seeds down to three
3. Stability experiment (rollout composition is the core question)

scGPT is not on this list: GEARS cannot test composition, so scGPT is the only model that can.

---

## Working conventions

- **Branches:** `main` must always pass `pytest -q`. Do the work on `shreyan/<topic>` or `datta/<topic>` and merge when it works
- **Never commit** data or model checkpoints. `.gitignore` covers `data/`, `models/`, `*.h5ad`, `*.pkl`, `*.pt`, `*.zip`
- **Results and figures are committed** (`results/`, `figures/`) so both of us work from the same numbers. Keep each file under 5 MB
- **Results contract:** every prediction is one row in the schema in `src/rolloutprobe/schema.py`
  - Nulls write `results/baselines.csv`
  - Each model writes `results/model_<tag>.csv`
  - Figures read whatever is there
- **New model:** add an adapter under `src/rolloutprobe/models/` behind `predict(X, pert) -> X`, then pass `roundtrip_check.py` before anything else
- **Changing a design rule** (split, metrics, schema): add a dated line to "Key decisions" first and tell the other person
- **Shared drive for results/figures:** *(add link)*
- **Execution plan doc:** *(add link once shared)*

---

## Log

*One line per meaningful result or change, newest first. This doubles as the record for the final report's team contributions section.*

- 2026-11-23 [D] Optional replication. GEARS training seeds 2 and 3 on both splits (no torch seed, so these are the run-to-run spread). Joint MSE@20DEG advantage over addition, seeds 1/2/3: strict -0.149 / -0.117 / -0.113, standard -0.167 / -0.211 / -0.163; carried order gap 0 in all six, restated 0.12-0.32. Joint A3 top-20: strict 0.01 / 0.04 / -0.01 (no interaction knowledge), standard 0.11 / 0.29 / 0.23 (some, from seen doubles; standard seeds test different pairs: 71 / 80 / 74). scGPT s2 and s3 stability, drift and Part B match s1 (step ratio at step 2: 0.23 / 0.26 / 0.23; last_tokens ratio_to_input 0.96 / 0.92 / 0.99). New `scripts/diagnostics.py` (split seed 0): carry GEARS 1.00, scGPT 0.15 / 0.22 / 0.15, CPA 0.39; corr(A2 vector, -D_A) scGPT 0.96, CPA 0.88; predicted-cell variance 3-6% (scGPT) and 2% (CPA) of control. Interaction-blind A3 references from half-1 singles: forget-A 0.20, shrink-sum 0.21 (top-20), so scGPT's A3 0.12-0.16 shows no interaction knowledge
- 2026-11-23 [D] CPA (8b, seed 1, 65 epochs, Gaussian loss on log-normalised X): joint MSE@20DEG advantage over addition -0.505 [-0.573, -0.436], 2% of pairs better; singles fit Pearson delta 0.26 (under-fit). A2 excess +1.64 [1.40, 1.87], driven by erasure of the A state (e(Xa)-e(X0) corr 0.88 with -D_A, 0.98 on the top-20 DEGs; split seed 0, scripts/diagnostics.py), not composition. A3 joint +0.008 (CI includes 0); measured-input carried +0.23 equals the pure-erasure reference computed on half 2 (0.22; its input cells share sampling noise with the half-2 target, so 0.22, not 0, is the floor for this arm). Part B: basal latent keeps interaction signal (cross-half 1.36 [0.74, 2.16]) that no prediction path uses. Both the A2 and Part B predictions in TASKS were wrong
- 2026-11-23 [D for S] scGPT, 3 training seeds x 5 split seeds (best val Pearson delta 0.271 / 0.168 / 0.387). Joint advantage over addition -0.093 / -0.286 / -0.107; carried rollout -0.360 / -0.414 / -0.314. A2 excess +1.18 / +0.97 / +1.11, all CIs above 0, seeds agree; but output carries only 15-22% of the input state (split seed 0) and predicted cells have 3-6% of control variance: scGPT overwrites its input (data/objective failure). A3 joint 0.16 / 0.12 / 0.12 (ceiling 0.87), at or below interaction-blind references (0.18-0.22). Part C gate not met (carried A3 >= joint). Stability saturates (step ratio 0.23 at step 2). Round-trip PASS on raw r only (delta r 0.04-0.24). Part B: last-layer tokens pass the interaction through (ratio 0.96)
- 2026-11-23 [D for S] GEARS retrained (models lost with old clone). Strict joint 0.231 / 0.610 on 128 doubles, standard 0.252 / 0.618 on 71; an extra identical strict run gave 0.113, so with the midterm's 0.181 there is ~2x run-to-run spread (no torch seed). Rollout advantage (strict): joint -0.149, carried -0.079, restated ab -0.238; carried order gap ~1e-8, restated 0.173. A2 = 0 (float rounding), A3 carried exactly 0, joint A3 0.011 strict / 0.107 standard (0.167 all genes). Stability step ratio exactly 1. Drift accuracy 0.94-1.00 vs scale 0.91. Round-trip rerun on the new model: PASS, saturation 1.0
- 2026-11-04 [D for S] GEARS seed 1, 20 epochs. Joint MSE@20DEG / Pearson delta: strict 0.181 / 0.673 on 128 doubles (additive on same pairs 0.082 / 0.872; GEARS better on 14% of pairs); standard 0.232 / 0.605 on 71 unseen doubles (additive 0.085 / 0.869). Round-trip on strict: PASS, saturation ratio exactly 1.0. GEARS's forward pass uses input expression only as a final residual (out = x + g(pert)), so its predictions are state-independent and carried rollout is exactly x + g(A) + g(B)
- 2026-11-04 [D] Baselines on Norman (131 doubles, strict split, 5 seeds): additive best, MSE@20DEG 0.081, Pearson delta 0.873; low-rank additive 0.140 / 0.789. Eta split-half Spearman 0.944, 61% of eta^2 is signal. Additive MSE by eta tertile 0.028 / 0.063 / 0.152 (Spearman 0.82 vs eta)
- 2026-11-03 [S] Scaffold built and tested on synthetic data; repo initialized
