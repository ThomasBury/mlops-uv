# AceBet course plan

**Status:** approved, 2026-12-07. **Baseline:** `main` at `a3c598f`, package version 0.4.2.

This plan makes AceBet a concept-first course on production machine learning for time-ordered tabular data. It also removes the legacy predictor that shares the course's package. It merges a project review (scored 6/10) with an adversarial review of that review. The evidence is in each milestone's "Why" and in [Appendix B](#appendix-b-baseline-and-evidence). Numbers marked † come from one-off review scripts outside the repository.

## 1. Goal

Each lesson teaches a transferable concept with practical guidance, then uses `src/acebet` to show it on time-ordered tabular data. The tennis forecast is the vehicle, not the objective.

- **Audience:** data scientists moving into ML engineering, junior ML engineers, and software engineers who put statistical models into production.
- **Scope:** the lifecycle, from the prediction contract to monitoring and safe replacement. Environment locking, packaging, containers and CI/CD stay in the main path.

The plan is done when all five of these hold:

1. **Sound method:** the model respects the problem's symmetry. It's judged once on a holdout, under a protocol frozen beforehand.
2. **Coherent lifecycle:** a frozen model reads versioned feature state and forecasts matches that haven't been played. It's replaced only after a comparison with the current champion.
3. **Concept-first lessons** in lifecycle order, each with transfer to another problem.
4. **Low entry friction:** a clean clone of the course release works, and the expensive lessons start from archives.
5. **Independent evidence:** two or three pilot learners complete representative lessons and the capstone.

## 2. Ground rules

- Every PR leaves `main` green: tests, lint, format, types, coverage and the forecast workflow.
- Fix the code and the experiment before rewriting the lessons, so each lesson is rewritten once. The outline comes first, because it defines what the code must demonstrate.
- Learners follow a release, not `main`. While milestones C–F are in progress, the course README on `main` points to release 0.5.0.
- Freeze an evaluation protocol in a merged commit before any code scores its holdout, and score each holdout once. The 2021 final period (2021-09-01 to 2021-11-21) is spent for any redesigned model: the review scored alternatives on it.
- No new infrastructure. Parquet files hold the feature state, the existing MLflow registry holds the models, and one Uvicorn worker serves. Lessons name Feast, Evidently or Argo Rollouts as implementations of a concept; they don't become dependencies.
- Prefer deletion, and add no abstraction a milestone doesn't need.
- Version with SemVer. Under 0.x, a change to the CLI, the HTTP contract or the bundle format takes a minor bump. The `oss-pr` skill prepares the bump during PR delivery.

## 3. Milestones

| | Milestone | Outcome | Needs | Quoted numbers |
|---|---|---|---|---|
| A | Outline and decisions | 12-lesson outline; decisions settled; current lessons start from a clone | — | Unchanged |
| B | Remove the legacy stack | One code stack, course behaviour unchanged; release 0.5.0 | — | Unchanged (acceptance test) |
| C | Redesign the experiment | Symmetric model ladder on the natural scale; protocol frozen; holdout opened once | A, B | Change |
| D | Separate the model and feature lifecycles | A frozen model reads versioned rating snapshots; unplayed matches get forecasts | C | Serving numbers change |
| E | Release against the champion, and monitor | Two-part gate bound to both versions; reference profile; quality on mature cohorts | D | Release numbers change |
| F | Rewrite the lessons | 12 concept-first lessons; verification moved to tests | C–E and section 5 | Rewritten |
| G | Validate and release | Clean-clone run, pilot, course release | F | — |

A and B can run in parallel. Release 0.5.0 ships once both are merged. The separate review of Docker, packaging and CI/CD ([section 5](#5-separate-review-docker-packaging-and-cicd)) runs between B and F.

## 4. Milestone details

### A. Outline and decisions

**Why:**
- **The order follows the code's history.** The lessons follow the order the code was built in:
  - the release gate returns in six lessons;
  - the registry (M9a) comes after automation (M7);
  - monitoring is split between M6 and M8.
- **The first commands fail from a clone.** The first commands of M0, M1 and M3 need `course-v1-*` tags that were never pushed (`course/README.md:7`). The 14 local tags point at commits from before the squash merge, which aren't on `main`.

- [ ] Finish the outline in [section 6](#6-lesson-outline): one learning objective, one decision framework and three check questions per lesson. The check questions define what the code must demonstrate.
- [ ] Settle decisions 1–3 in [section 7](#7-open-decisions). Milestone C needs them.
- [ ] Make the current course start from a clone:
  - remove the tag commands from M0, M1 and M3, and the tag assumptions from M2 and M4a–M4c;
  - keep the M5 and M9a archives as entry points;
  - update `course/README.md`.
- [ ] Delete the 14 local `course-v1-*` tags, after confirming nobody else uses them.

**Done when:**
- The outline and decisions are merged into this file.
- M0's first command works in a fresh clone of the GitHub repository.
- `git tag -l 'course-v1-*'` is empty.

### B. Remove the legacy stack

**Why:**
- **Two stacks share one package.** An untaught predictor (LightGBM, JWT login, rate limiting) has 3,281 legacy-only source lines. The course has 1,891 course-only lines, and 1,483 lines are shared. The README advertises the predictor (`README.md:16-26`).
- **Most tests serve the legacy stack:** 341 of the 474 tests are in legacy-only files and 100 in mixed files. Only 33 are course tests.
- **Six runtime dependencies** exist only for the predictor.
- **Shared files couple the stacks.** Both use `features.py`, and the course hashes whole source files twice:
  - Serving refuses a bundle when `features.py` changes (`historical_forecast.py:190-198`). A docstring edit in a LightGBM-only function produced "Forecast feature source differs at features.py."
  - Evaluation refuses a bundle when any of six hashed sources differs, including `features.py` and `model_artifacts.py` (`train/historical_evaluation.py:232`, `:586`).
- **Tooling targets the legacy app:** the Docker `runtime` stage, the main CI workflow, the 100% coverage gate and `.env.example`.

**Preserve:** tag `v0.4.2` (`e5797bd`, on GitHub) contains the whole legacy stack and predates the course. The 0.5.0 release notes and the README point there. An `archive/legacy-predictor` branch is optional.

Tasks (the file inventory is in [Appendix A](#appendix-a-legacy-inventory)):

1. **Keep the shared pieces the course uses:**
   - Move `elo_win_probability` (`features.py:194`) into `dataprep/historical_replay.py`, its only course caller, and delete `features.py`.
   - Reduce `model_artifacts.py` to `read_json`, `write_json`, `sha256_file` and the helpers they call.
   - Reduce `settings.py` to `ObservabilitySettings` and its validators.
   - Delete `record_prediction_metrics` and `record_sample_data_prediction` from `app/observability.py`. The course middleware uses the rest.
2. **Delete** the legacy modules, packaged assets, data files, tests, recipes and variables in Appendix A.
3. **Rewrite the mixed tests** for the course instead of deleting them:
   - `test_settings.py`: keep the logging, tracing and observability-settings tests, and drop the secret, JWT and `AppSettings` tests.
   - `test_phase6_distribution.py`: check that the wheel holds no data files and that its metadata lists only course dependencies. A clean install must run `acebet-replay` and serve `acebet.app.historical:create_app`.
   - `test_project_contract.py`: drop the packaged-model test and keep the Docker and CI-pin tests. Check the CLI help of the course modules the justfile calls.
   - `test_login_recipes.py`: keep the loopback check for `docker-smoke`. Drop the login check and the deleted recipes.
4. **Dependencies:**
   - Remove `lightgbm`, `python-jose[cryptography]`, `bcrypt`, `slowapi`, `python-multipart` and `fastapi-cli`, plus `[tool.fastapi]`.
   - Remove `package-data`: the course loads bundles, not packaged files.
   - Run `uv lock`, and check that the diff only removes packages.
5. **Source hashing:**
   - Drop `features.py` from both hashed lists. Drop `model_artifacts.py` too: it no longer affects a prediction.
   - Rebuild the prerequisite archives with `course/build_prerequisites.py`, and update `course/bundles/SHA256SUMS`.
6. **justfile:**
   - `coverage`: its 100% branch gate names four legacy files (`justfile:46`). Gate `app/historical.py` instead; it's at 97%, with line 102 not covered. Add `historical_forecast.py` when milestone D rewrites it.
   - `review`: run the course checks only.
   - `docker-smoke`: build the `historical-forecast` image from the M5 prerequisite archive, as `course/m5.md:246-254` does. Keep the non-root check. The `/app`-contents check (`justfile:383`) expects only `.venv`, but this image adds `forecast` (`Dockerfile:54`), so expect both. Probe `/healthz`, `/readyz` and the F01 forecast.
7. **Dockerfile:**
   - Remove the legacy `HEALTHCHECK` and `CMD` from `runtime` (lines 44–47).
   - Delete the `release` alias (line 61), so that `historical-forecast` is the last stage.
   - LightGBM needed `libgomp1`. Drop it if the smoke test passes without it.
8. **CI:** in `main.yaml`, delete the `data-check-sample feature-state-check train-check` step (line 55). The Docker job (line 69) runs the new smoke test.
9. **Text:**
   - Replace the README's "Run the packaged predictor" section with a pointer to `v0.4.2`.
   - Prune `.env.example` to the observability variables.
   - Delete `docs/stylesheets/brand.css`; nothing references it.
   - Update the package description and keywords, which still describe a betting app.

**Done when:**
- This search finds nothing outside this plan: `git grep -nE 'lightgbm|jose|slowapi|bcrypt|AppSettings|acebet\.app\.main|acebet\.features|predict_winner|raw_to_prepared|train\.train'`.
- The course tests pass with no assertion changed except source digests, and the numbers in Appendix B.1 are unchanged.
- These pass, with the coverage threshold not lowered:
  - `just test`, `lint`, `format-check`, `typecheck` and `coverage`;
  - `just package-check` and `docker-smoke`;
  - the forecast workflow.
- Serving and evaluation hash only `dataprep/historical_results.py`, `dataprep/historical_replay.py`, `forecast.py` and `train/historical_evaluation.py`.
- The PR reports the test count and wall time against the baseline.
- It's released as 0.5.0, and the release notes list the breaking changes: the legacy HTTP API, CLIs, model and package data are removed.

**Coverage risk is low.** The course tests plus `test_settings.py` (114 tests, 159 s) reach 90% branch coverage over the course modules. The lowest module is `forecast.py` at 71%: the uncovered lines are its CLI, which the packaging test runs.

### C. Redesign the experiment

**Why:**
- **The model learns player-order effects.** `p1` is the player whose ID sorts first as text. The pipeline (`train/historical_evaluation.py:131`) has an intercept, a per-surface offset and a centring scaler. The API returns the complement for swapped requests (`historical_forecast.py:154`), so the defect is statistical. At equal ratings, the fitted probability that the first player wins is 0.4965 on clay, 0.5082 on grass and 0.4983 on hard†.
- **C means something different in each fold.** The scaler is fitted per fold. At the tuned C, the prior SD on the Elo slope per 400 rating points is 2.75, 1.13 and 0.89 in the three folds. It's 0.77 in the final fit, against 2.30 for Elo†. That prior is centred on "ratings carry no information".
- **Ratings warm up.** The rating-gap SD is about 19, 46 and 58 in the three training windows and 103.5 in the final period†. Fold 1 prefers C = 0.001, and folds 2 and 3 prefer 0.03.
- **The tuning gain is noise.** Paired within each fold, the loss with the tuned C minus the loss with C = 1 is:
  - fold 1: −0.0023 [−0.0057, +0.0015]†;
  - fold 2: −0.0011 [−0.0055, +0.0035]†;
  - fold 3: −0.00001 [−0.0029, +0.0020]†.
- **The holdout is spent.** The review scored alternative models and a C sweep on the final period, which `course/m4c.md:3` tells learners to open once.

Tasks:

1. **State the deployment scenario** (decision 2): when the service launches, with what history, and how often it retrains. The scenario fixes the warm-up, the folds and the holdout.

   | Scenario | Evaluation |
   |---|---|
   | Launch without history | Include the cold-start period |
   | Launch with established ratings | Warm ratings up on earlier history, then evaluate |
   | Periodic retraining | Walk forward after the warm-up |
   | Unfamiliar players | Report the cold-start subgroup separately |

2. **Use the natural scale** z = (R₁ − R₂) / 400, and drop the fitted scaler.
3. **Fix the model ladder in advance.** Every rung is symmetric by construction: no intercept and no surface offset.

   | Model | P(first player wins) | Fitted parameters |
   |---|---|---|
   | Coin flip | 0.5 | 0 |
   | Elo | σ(ln 10 · z) | 0 |
   | Calibrated Elo | σ(β z) | 1 |
   | Surface slopes | σ(β_s z), from three gap × surface columns | 3 |

   Don't add the global gap to the three interaction columns: it's collinear with them. The ladder tests whether the Elo slope varies by surface, not whether players are stronger on some surfaces. Surface-specific ratings stay an optional exercise.
4. **Penalty:** fit without one by default; that's one to three slopes on about 1,500 matches. Show a fixed grid C ∈ {0.001, 0.01, 0.1, 1, 10} on the natural scale for each fold, as a sensitivity analysis, and explain C as a prior on the slope. Optuna becomes an optional extension (decision 4).
5. **Declare the selection rule in advance:**
   - Compare models by paired per-match differences, with weekly block intervals.
   - Keep the simpler model unless the interval for the improvement excludes zero.
   - State whether folds are weighted equally or by match count, and why.
6. **Report for each fold:**
   - the paired difference against Elo and against the next simpler rung;
   - the rating-gap SD;
   - the share of matches with a player who has few previous matches.
7. **Freeze the protocol** in a merged commit: scenario, windows, ladder, selection rule, gate, metric and bootstrap settings. Then score the holdout once:
   - *With 2022 data (decision 1):* add a pinned 2022 extract from the same source, with attribution. The preparation report counts each extract's exclusions by reason (section 6, L1). 2021 warms up the ratings and is used for development; 2022 is the holdout. Aim for at least 20 non-empty weeks, and report a cluster-robust t interval next to the bootstrap.
   - *Without it:* score the 2021 final period, and label every quoted result "retrospective: this period informed the redesign".
8. **Delete the old pipeline:** intercept, offsets, scaler and Optuna search. The lessons may quote its results as history; tag `v0.5.0` reproduces them.
9. **Rebuild** the prerequisite archives, and update the tests.

**Done when:**
- A test checks every rung: swapping the players gives probabilities that sum to 1 within 1e-12, and 0.5 at equal ratings.
- The pipeline produces the diagnostics in task 6 itself, without one-off scripts.
- Git history shows the protocol commit before the first commit that records a holdout score.
- The holdout result is reported whatever it is. If the evaluation is retrospective, every place that quotes it says so.

### D. Separate the model and feature lifecycles

**Why:**
- **The service can't forecast an unplayed match.** I reproduced this with the last archived pair, 1756 v 6538, and a 2021-12-31 cutoff. The reply is `InvalidReplay` (`historical_forecast.py:131`).
- **Feature state can't advance without retraining.** Serving requires the exact training history (`historical_forecast.py:178`).
- **Every request rebuilds all ratings:** that's 17.7 ms of a 29.5 ms forecast†.
- **Cold starts are silent.** A player with no history gets the starting rating of 1500 without any flag (`historical_forecast.py:145`).

Each artifact gets its own lifecycle:

| Artifact | Lifecycle |
|---|---|
| Training data | Immutable once the model is trained |
| Model | Immutable until the gate replaces it |
| Rating snapshot | A new version per cutoff; old versions kept |
| Forecasts | Append-only |
| Outcomes | Arrive later, independently |

Tasks:

1. **Model metadata** records:
   - the training data's content hash and the training cutoff;
   - the feature-contract version: z, surfaces, cutoff rule and availability lag;
   - dependency versions;
   - golden predictions for F01 and three archived fixtures.

   Check the training-data hash when the model is evaluated and registered, not when it serves.
2. **Rating snapshots:** one Parquet file per cutoff, built from the results available by then (`available_at` ≤ cutoff) and never overwritten.
   - Columns: player, rating and matches played.
   - Metadata: the cutoff, the source content hash, the feature-contract version and the package version.
   - A correction to a past result appears only in later snapshots.
   - Add one recipe that builds a snapshot.
3. **Serving** loads the model and the latest snapshot at startup.
   - `/forecast` takes two player IDs, a surface and a cutoff. It no longer needs a fixture from the archive.
   - Each reply names the model version and the snapshot cutoff, and flags a cold start.

   Define and test these cases:
   - An unknown player gets the starting rating, a flag in the reply and a metric count (decision 5).
   - The same player twice returns 422.
   - A cutoff before the snapshot's returns 422, because the snapshot contains later results.
   - A snapshot older than the allowed age makes `/readyz` fail, and forecasts are refused.

   To replay a past day, start a worker on that day's snapshot.
4. **Check the snapshot instead of the history.** Serving stops checking the full history; it checks the snapshot's contract version, metadata and age instead. Keep the dependency-version and model-hash checks.
5. **Log every forecast,** append-only: request ID, model version, snapshot, inputs and probability. Reuse the M8 capture format instead of adding a store.
6. **Parity:** for each archived fixture, the online path must match the offline forecast within 1e-8. It uses the snapshot for that fixture's prior-day cutoff.

**Done when:**
- A forecast for 1756 v 6538 with a 2021-12-31 cutoff returns a probability.
- Appending results and building a new snapshot changes the forecasts and leaves the model hash unchanged.
- The parity test passes for every archived fixture.
- A test shows that a snapshot excludes results that weren't available at its cutoff.
- Every case in task 3 has a test.
- Forecasts no longer rebuild ratings. The PR reports median latency before and after, measured on the same machine.

### E. Release against the champion, and monitor

**Why:**
- **The gate compares with the wrong model.** It compares the candidate with Elo only (`historical_monitoring.py:186`), and `course/m9_registry.py:89` moves the `champion` alias on that result. A candidate can beat Elo and still be worse than the model in production.
- **Synthetic evidence goes through the real flow.** The successful promotion is rehearsed with synthetic scores, in the same flow as real evidence; the rehearsal replaces Elo's forecasts with `1 − label`.
- **Monitoring has nothing to compare against.** It has delayed-label quality (`quality_report`) and distribution metrics (`app/historical.py:31-44`), but no reference.

Tasks:

1. **Two-part gate,** with its rules declared in advance (decision 6):
   - *Minimum bar:* the candidate beats Elo on fixtures after its own training cutoff: C's holdout for the first model, and the incumbent check's fixtures for each later candidate. Today's `promotion_check` makes this comparison.
   - *Incumbent check:* candidate and champion are scored on the same fixtures, all after both training cutoffs.
   - *Alternative, shadow traffic:* the champion answers, and the candidate scores the same requests. They're compared once the outcomes mature.
   - *First champion:* Elo, registered as a model with no fitted parameters. It's the minimum bar's reference, so this rule promotes it without a review. The prerequisite builder seeds the course registry this way, instead of with a synthetic approval (`course/build_prerequisites.py:73-78`). If C's selected model is Elo or fails the minimum bar, Elo stays champion. The release lessons then show a refusal, and the isolated rehearsal shows a promotion.
2. **Bind the approval** to the candidate version, the champion version, the hash of the fixture set and the rule. `promote` holds a lock from re-reading the alias to moving it, and refuses if the champion changed after the review. Without the lock, two promotions approved against the same champion could both pass the check.
3. **Isolate synthetic rehearsals:** they write to their own registry and mark their approvals as synthetic. Promoting one into the course registry fails.
4. **Save a reference profile** with the model: quantiles of z and of the probability, the surface mix and the cold-start rate. Use the bins of the existing Prometheus histograms.
5. **Extend `quality_report`** to cover the categories below:
   - Compute quality on mature cohorts only, and never count a missing outcome as a loss.
   - PSI or Wasserstein distance stay optional.
   - Drift starts an investigation. Retraining goes through the gate, never automatically.

   | Category | AceBet signal |
   |---|---|
   | Service health | Latency, errors, readiness |
   | Data quality | Invalid requests, unknown players |
   | Freshness | Snapshot age |
   | Input drift | Rating-gap distribution against the reference |
   | Prediction drift | Probability distribution against the reference |
   | Outcome maturity | Share of forecasts with an outcome |
   | Degradation | Log loss and calibration on mature cohorts |
   | Relative performance | Champion and candidate against Elo |
6. **Keep** the rollback tests.

**Done when:**
- Tests show three refusals:
  - a candidate that beats Elo but loses to the champion is rejected;
  - a champion change between review and promotion invalidates the approval, so of two promotions approved against the same champion, only the first succeeds;
  - a synthetic approval can't promote in the course registry.
- The prerequisite builder seeds the course registry with Elo as its first champion, without a synthetic approval.
- Every row of the table comes from a named metric or report field, and a test covers it.
- The replay report computes every category, so the lesson can show drift without degradation from real output.

### F. Rewrite the lessons

**Why:**
- **Verification crowds out teaching.** The 14 lessons hold 10.5k words, 88 code blocks and about 100 checks, and hashes or digests come up 92 times.
- **The vocabulary is missing.** These terms never appear: point-in-time, training-serving skew, feature store, label delay, shadow, canary and lineage. Yet the code implements most of them.
- **The concurrency guidance is thin.** M5 covers it in two paragraphs around a lab (`course/m5.md:160-220`).

Every lesson follows this template:

1. **Objective:** one sentence.
2. **Concept and guidance:**
   - the production problem;
   - the options, and when each applies;
   - common mistakes and their mitigations.
3. **In AceBet:** the minimal code path in `src/acebet`, with short excerpts.
4. **Predict, run, interpret:** one experiment.
5. **Transfer and limits:** where the method also applies (fraud, credit, insurance, delivery) and where it fails.
6. **Check:** three concept questions and one practical exercise.
7. **Tools:** the production tools that implement the concept, named last.

Tasks:

1. **Write the 12 lessons** of [section 6](#6-lesson-outline) to the template. Map every current section to a new lesson, or delete it on purpose.
2. **Move verification out of the lessons.** Hash tracing, and assertions that only confirm outputs, go to tests or a short appendix. Hashes stay where they teach integrity, provenance and trust (L7).
3. **Add a claims test** that checks every number a lesson quotes against the recorded outputs.
4. **Teach Docker, packaging and CI/CD where the lifecycle needs them,** using the outcome of section 5:
   - L1: environment locking.
   - L7: a wheel carries code and a registry carries models. The legacy model that shipped inside the wheel is the counterexample.
   - L8: the image as the deployable unit.
   - L11: CI/CD as two pipelines, one that promotes models through the registry and one that rolls out the service through the image.
5. **Write L8's serving guidance** for an in-process scikit-learn model:
   - *The event loop:* `async def` handlers run on the loop, and `def` handlers run in the AnyIO thread pool (40 threads by default). Never block the loop: no `time.sleep`, synchronous HTTP or database clients, or `model.predict` inside `async def`. Use `def`, or `run_in_threadpool`.
   - *Measure before you scale:* threads keep the loop responsive, but native code may or may not release the GIL. In AceBet, 1, 4 and 8 threads gave 26, 33 and 34 forecasts/s†. Scale with processes after checking memory use and native thread counts.
   - *Less work per request:* precompute features in snapshots where freshness allows. Score in batch when the requests are known in advance.
   - *The labs:* keep the `sleep()` lab and add the real workload.
   - *Practicalities:* wait up to 60 s for readiness. Prometheus needs multiprocess mode with several workers; one worker is enough for the course.
6. **State each assumption where its concept appears:**
   - The data covers selected 2021 ATP Main tour and Masters matches, completed ones only.
   - Results are assumed available two days after the event date.
   - A win probability is not a betting edge.
   - With few weekly blocks, the interval is approximate.
7. **Keep the entry points:**
   - Rebuild the entry archives for the lessons with expensive upstream steps; today these are M5 and M9a.
   - Keep the M10 capstone and its checker.
   - Offer M7's facilitated audit as an optional exercise in L11.
8. **Rewrite `course/README.md`:** one release, and a lesson table with objectives, durations and entry points.

**Done when:**
- Each lesson presents its objective, concept and guidance before the first command.
- The claims test passes.
- Every current lesson section is mapped to a new lesson or removed on purpose.

### G. Validate and release

- [ ] Add a CI job that runs every lesson's commands from a fresh clone, on a schedule and on demand.
- [ ] Regenerate the entry archives from the release candidate.
- [ ] Pilot with two or three target learners:
  - They take L1, L3, L4, L8, L10 and the L12 capstone.
  - Record setup time and failures, their answers to the check questions, and the capstone checker's result.
  - Fix what they missed, without adding features.
- [ ] Tag the release, publish release notes, and point the course README at the tag. Use 1.0.0 if you declare the course stable (decision 8).

**Done when** (the thresholds are proposals):
- The fresh-clone job passes.
- Every pilot learner completes setup without help.
- At least two learners answer each lesson's check questions correctly (both, in a pilot of two). Otherwise, revise the lesson and test it again.
- At least two learners pass the capstone checker (both, in a pilot of two).
- The release is tagged, and its README's first command works.

## 5. Separate review: Docker, packaging and CI/CD

These stay in the main course. This review decides what they should teach. Run it after B, on the cleaned repository, and before F. Start from these points:

- **Image strategy:** the image contains a model only when it's built with a named context (`Dockerfile:50-59`). There are two options:
  - bake the model in, which gives one image per model version;
  - load it from the registry at startup, which gives one image per code version.

  The choice shapes L8 and L11.
- **Release artifacts:** the `v*` tags stop at `v0.4.2`, and there's no changelog. Decide whether to publish the wheel and the image. The prerequisite archives could become release assets instead of files in git.
- **CI:**
  - `main.yaml` runs a Python matrix, integration checks and a Docker job.
  - The weekly `forecast.yaml` repeats the pinned 2021 replay, which only catches workflow regressions (`course/m7.md:74`). Its value changes once D and E exist.
  - The action pins and Dependabot are already tested (`test_project_contract.py`).
- **Trust:** a digest proves integrity, not origin. Decide whether L7 or L11 demonstrates signing or artifact attestations, or only names them.

## 6. Lesson outline

Each lesson has one objective, one decision framework and three check questions. Learners answer the questions from AceBet's code and outputs, so the questions define what the code must demonstrate. Where the evidence doesn't exist yet, the milestone that builds it is named in brackets.

| Lesson | Objective: the learner can… | AceBet example | Decision framework | Replaces |
|---|---|---|---|---|
| L1 Prediction contract | define the decision, prediction time, target, population and baseline; work in a locked environment | F01; the 235 excluded rows, 165 of them unfinished scores, read as void bets; `acebet-replay` | probability or class; which baseline | M0 (its wheel moves to L7) |
| L2 Data contracts and lineage | rebuild a dataset from a pinned source and prove it's the same | normalization in `historical_results.py`, content hash, a conflicting record | where to validate; snapshot or versioned table | M1 |
| L3 Point-in-time features | build features only from what was available at prediction time | `results_as_of`, `ratings_as_of`, rating snapshots; log loss 0.674 with point-in-time features, 0.589 with leaky ones | precompute or compute on request; handling corrections | M2 |
| L4 Credible evaluation | design an evaluation that matches the deployment scenario | scenario table, temporal folds, label maturity, warm-up, symmetry test | the scenario table in milestone C | M3 |
| L5 Model selection and tracking | choose between models by paired differences and a rule fixed in advance | the ladder, the C grid, MLflow runs | grid or Bayesian search; when a gain is noise | M4a, M4b |
| L6 Holdout judgment | freeze a candidate, open the holdout once and report honest uncertainty | the gate against Elo on the 2022 holdout; how the 2021 final period was spent | superiority or non-inferiority; few independent blocks | M4c |
| L7 Artifacts, packaging and registry | trace, verify and trust a released model | model metadata, golden predictions, `champion` alias; wheel against registry | integrity, compatibility, behaviour, provenance, trust | M4b's recovery, M9a, M0's wheel |
| L8 Serving | serve fresh forecasts online without blocking | `app/historical.py`, snapshot loading, the image | batch or online; `def` or `async def`; threads or processes | M5 |
| L9 Observability | diagnose a slow or failing request from logs, metrics and traces | request IDs, Prometheus metrics, traces | what to log, count and trace | M6, first half |
| L10 Model monitoring | tell drift from degradation when labels arrive late | `quality_report`, reference profile, replay clock | which signal triggers which action | M6, second half; M8 |
| L11 Automation and safe release | automate candidate review and replace a champion safely | `forecast-candidate`, the two-part gate, shadow scoring, rollback, the two pipelines | when to retrain; shadow, canary or blue-green | M7, M9a, M9b |
| L12 Transfer | apply the same contracts to a new problem | parcel delays at booking | what carries over (cutoff rule, label maturity, paired comparison) and what the problem changes (prediction time, label delay, baseline) | M10 |

These tools are named last, one or two per lesson:
- data and features: uv, Pandera, DVC, `pandas.merge_asof`, Feast;
- evaluation and tracking: scikit-learn's `TimeSeriesSplit(gap=…)`, MLflow, Optuna, skops;
- serving and operations: FastAPI, Uvicorn, Docker, Prometheus, OpenTelemetry;
- monitoring and release: Evidently, NannyML, GitHub Actions, Argo Rollouts.

### Check questions

**L1 Prediction contract**
1. At noon on 10 June 2030, a reader asks for F01 as (P02, P01). What does the program return, what may it use, and which test fails if it answers in the wrong order? *Evidence:* `probability_for_first_player` and `tests/test_forecast.py`.
2. The archive excludes 235 of its 2,091 rows, 165 of them unfinished. Read as bets, what are those rows? Which population do the scores then describe, and which baselines must every model beat on it? *Evidence:* the exclusion count in the preparation report and its breakdown by reason (C); prevalence and Elo scored on the fixtures of every model.
3. A colleague gets a different log loss from the same commit. Which file pins the environment, which command refuses to run when it disagrees with `pyproject.toml`, and what does a wheel install leave unpinned? *Evidence:* `uv.lock`, `uv run --locked` and the wheel's dependency ranges.

**L2 Data contracts and lineage**
1. Two builds of the 2021 extract give Parquet files with different bytes. How do you show that they hold the same history, and which digest changes if one score changes? *Evidence:* the source and content digests in the preparation report.
2. Match 369751 appears twice with different scores. Should the build keep the first copy, keep the last one or stop? What would each choice do to a rebuild from the same rows in another order? *Evidence:* the conflicting-duplicate error and its test.
3. The provider regenerates its files every night. What do you pin and record so that another reader can rebuild the 2021 and 2022 histories, and when would a versioned table serve better than a pinned snapshot? *Evidence:* the pinned extracts, with source, licence and digests in the Parquet metadata (2022: C).

**L3 Point-in-time features**
1. Berrettini won on 7 January and plays again on 9 January. Under the two-day availability rule and the prior-day cutoff, does the 9 January forecast use that win? What if results arrived after one day? *Evidence:* `available_at`, `prior_day_cutoff` and `results_as_of`.
2. A correction to F01's prior result arrives at 12:30, after the noon cutoff. Which version does the noon forecast use, and which do later forecasts use? How do you prove that a precomputed snapshot excludes the correction? *Evidence:* corrections in `results_as_of`; the snapshot test (D).
3. Leaky ratings lower mean log loss from 0.674 to 0.589 on the same 1,487 fixtures. Why can't you use the better score, and which check would have caught the leak? *Evidence:* the leaky and point-in-time replays; `mature_indices`; the shuffled split's count of training labels after the cutoff.

**L4 Credible evaluation**
1. The service launches on 1 January 2022 with ratings from 2021 (decision 2). Which matches develop the model, which judge it, and why can't the 2021 final period judge it any more? *Evidence:* the windows in the frozen protocol (C).
2. In fold 1, a match played on 27 February becomes available on 1 March. May it train the model that must be ready at 23:59:59 UTC on 28 February? Which function enforces the answer? *Evidence:* `mature_indices` and the fold membership file.
3. Swap the two players: the probabilities should sum to 1, and equal ratings should give 0.5. Which test checks this for every model, and which model features would break it? *Evidence:* the symmetry test on every rung (C).

**L5 Model selection and tracking**
1. Calibrated Elo beats Elo by a small margin over three folds. Which paired interval would make you keep Elo anyway, and why doesn't the spread of losses between folds answer the question? *Evidence:* paired per-fold differences with weekly block intervals (C).
2. The models are fitted without a penalty (decision 3). On the natural scale z = gap / 400, what does C = 0.01 assume about the Elo slope, and when would a grid or Bayesian search be worth its cost? *Evidence:* the per-fold C grid (C).
3. A colleague has only the MLflow run ID. What must the run record for them to refit the model and get the same F01 probability? *Evidence:* the selection run's fingerprints, dependency versions and parameters; golden predictions (D).

**L6 Holdout judgment**
1. The review scored new models on the 2021 final period after the course had opened it. What did that cost, and what does the protocol commit prove about the 2022 holdout? *Evidence:* git history shows the protocol commit before the first holdout score (C).
2. The current candidate is worse than Elo in 7 of 9 weeks, and the weekly bootstrap interval for its extra loss is [+0.00019, +0.00547]. What can you conclude, and how far can you trust an interval built from nine blocks? *Evidence:* the weekly bootstrap next to a cluster-robust t interval (C).
3. The redesigned model ties with Elo on 2022. What goes in the lesson? When is non-inferiority the right test instead of superiority, and when must its margin be fixed? *Evidence:* the rule in the frozen protocol (C); decision 6 (E).

**L7 Artifacts, packaging and registry**
1. The served model's SHA-256 matches its record. What does that prove, and what doesn't it prove about where the model came from? *Evidence:* model metadata with digests and run IDs (D); signing or attestations if section 5 adopts them.
2. The legacy wheel shipped a fitted model as package data. Why should a registry carry models instead of the wheel? *Evidence:* a wheel without data files (B); the `champion` alias in the MLflow registry.
3. After a scikit-learn upgrade, the model still loads. How do you tell whether it still behaves the same? *Evidence:* recorded dependency versions and golden predictions (D).

**L8 Serving**
1. An `async def` handler calls `model.predict` directly. What happens to a health probe that arrives during a burst of forecasts, and what are two fixes? *Evidence:* the blocking lab, with the real workload added (F).
2. Throughput barely rises from four to eight threads. What limits it, and what do you measure before adding worker processes? *Evidence:* the thread-count measurement in the same lab (F).
3. The container must forecast tomorrow's match, 1756 v 6538. Which model and rating snapshot does it load, how does the reply show their versions, and when should `/readyz` fail? *Evidence:* snapshot loading, the reply fields and the readiness tests (D).

**L9 Observability**
1. A forecast took two seconds. Starting from its request ID, which log line, metric and trace span locate the slow step? *Evidence:* request IDs in logs and traces; latency histograms.
2. Which of these may label a metric: surface, model version, player ID, request ID? Where does the rest go? *Evidence:* `acebet_forecast_surface_total`, labelled by surface only.
3. After a deployment, readiness fails while liveness passes. What does each probe check, and what should the platform do in each case? *Evidence:* `/healthz` and `/readyz` in `app/historical.py`.

**L10 Model monitoring**
1. On 15 October, only some of September's forecasts have outcomes. Why can't you score September yet, and why must a missing outcome never count as a loss? *Evidence:* `quality_report` scores the outcomes available at its report time and reports label coverage.
2. The rating-gap distribution moves away from the reference while log loss on mature cohorts holds. Is that drift, degradation or both, and what do you do next? *Evidence:* the reference profile and the drift fields (E).
3. Which signal triggers an investigation, which a retraining through the gate, and which a rollback? *Evidence:* the monitoring table, each row tied to a named metric or report field (E).

**L11 Automation and safe release**
1. A candidate beats Elo but loses to the champion on fixtures after both training cutoffs. What does the gate decide, and why isn't beating Elo enough? *Evidence:* the two-part gate and its refusal test (E).
2. The champion changes between review and promotion. Why must the approval lapse, and what does it bind to? *Evidence:* the approval record and its refusal test (E).
3. When would you choose shadow scoring over a canary or a blue-green release here, and what does a rollback restore: the model, the snapshot or the image? *Evidence:* shadow scoring (E), the rollback tests and the two pipelines (F).

**L12 Transfer**
1. A parcel operator forecasts late delivery at booking. What are the prediction time, the label and its delay, and which scans may the depot feature use? *Evidence:* the M10 starter and its data dictionary.
2. The starter's depot feature has a timing defect. Which scans can it see that the operator couldn't, and which checker probe exposes it? *Evidence:* `m10_check.py`.
3. After the repair, the candidate's paired loss is close to the baseline's and some labels are still pending. Do you deploy it? Which AceBet rule decides, and what would you monitor first? *Evidence:* the paired difference in the report; the worked solution.

## 7. Open decisions

| # | Decision | Default or settled answer | Needed by |
|---|---|---|---|
| 1 | Does the source publish 2022 results under terms that allow a pinned extract? | **Settled 2026-12-07: yes.** The source publishes one CSV per season from 2021 to 2026 under CC BY 4.0, which allows redistribution with a credit link. The 2022 file has the same 19 columns. The course's selection (ATP Main tour and Masters, rounds 4–12) gives 2,220 rows in 39 non-empty weeks before the exclusions. The files are regenerated nightly, so C pins an extract | C |
| 2 | Deployment scenario | **Settled 2026-12-07:** launch on 2022-01-01 with ratings from 2021. 2021 warms up the ratings and develops the model, which is frozen at launch. The 2022 extract is the holdout, scored once | C |
| 3 | Penalty | **Settled 2026-12-07:** none. The C grid is reported per fold as a sensitivity analysis only | C |
| 4 | Optuna's role | An optional extension. Remove it from the `mlops` group if the main path stops using it | C |
| 5 | Cold-start rule | Starting rating, flagged and counted | D |
| 6 | Rule against the champion | Non-inferiority within a margin fixed in advance. The superiority test against Elo stays | E |
| 7 | Image strategy | From section 5 | F |
| 8 | Version of the course release | 1.0.0 if the course is declared stable | G |
| 9 | Pilot learners | Two or three data scientists moving into ML engineering | G |

## 8. Risks

| Risk | Mitigation |
|---|---|
| The 2022 extract turns out unusable (decision 1 found it published) | Use the retrospective path in C. The spent holdout becomes L6's example of how a holdout gets used up |
| The redesigned model still doesn't beat Elo | Write L5 and L6 after the holdout is opened. A model that fails the gate is a valid result |
| Lessons on `main` lag behind the code during C–F | Learners follow release 0.5.0, and the README on `main` says so |
| Scope creep | Section 2's no-new-infrastructure rule. Anything else goes on a later list |
| The timings came from a loaded 4-core machine (load average 11–13) | Compare before and after only on the same machine |

## Appendix A. Legacy inventory

As of `a3c598f`. Paths under `src/acebet/` are written relative to it; other paths start with the top-level folder they're in.

**Delete:**

| Area | Paths |
|---|---|
| Application | `app/main.py`, `app/runtime.py`, `app/routers/` (4 files), `app/dependencies/` (6 files) |
| Data preparation | `dataprep/dataprep.py`, `dataprep/raw_to_prepared.py` |
| Training | `train/train.py`, `train/estimators.py`, `train/promote.py` |
| Shared module | `features.py`, after moving `elo_win_probability` |
| Packaged assets | `src/acebet/data/`: the `model_2026-08-02-12-59-07` model with its metadata and card, `promoted_model.json`, three feather files and `__init__.py` |
| Repository data | `data/atp_data_production.feather` (4.4 MB), `data/raw/atp_matches_sample.csv` |
| Tests (341) | `tests/test_acebet.py`, `test_feature_contract.py`, `test_model_artifacts.py`, `test_phase3_selection.py`, `test_phase5_fastapi.py`, `test_phase6_critical.py`, `test_raw_to_prepared.py`, `test_temporal_holdout.py` |
| justfile recipes | `data-check`, `data-build`, `data-check-sample`, `feature-state-check`, `_build-local-player-state`, `refresh-feature-state`, `train-check`, `train-local`, `promote-local`, `train-local-mlflow`, `rebuild-artifacts`, `_require-local-auth-config`, `serve`, `serve-with-assets`, `_require-local-api`, `root`, `healthz`, `readyz`, `metrics`, `docs`, `token-json`, `token`, `users-me`, `predict-testing`, `predict-production`, `manual-live`, `manual`, `_require-docker-env-file`, `_require-docker-assets`, `docker-run`, `docker-run-with-assets` |
| justfile variables | `base_url`, `ACEBET_DEMO_USERNAME`, `ACEBET_DEMO_PASSWORD`, `docker_host_port`, `predict_payload` |
| Other | `docs/stylesheets/brand.css` |

The lessons call only `forecast-*` recipes. The README's legacy section, which B removes, calls `serve` and `predict-production`.

**Rewrite or shrink:**
- Modules:
  - `model_artifacts.py`, `settings.py` and `app/observability.py`;
  - `dataprep/historical_replay.py`, which receives `elo_win_probability`;
  - the hashed lists in `historical_forecast.py` and `train/historical_evaluation.py`.
- Tests: the four mixed test files (100 tests).
- Packaging and tooling:
  - `pyproject.toml` and `uv.lock`;
  - the `coverage`, `review`, `docker-build` and `docker-smoke` recipes;
  - the `Dockerfile` and `.github/workflows/main.yaml`.
- Text: `README.md` and `.env.example`.
- Archives: `course/bundles/`.

**Keep:**
- the course modules;
- these recipes: `forecast-*`, `setup`, `test`, `unit-test`, `integration-test`, `lint`, `format-check`, `typecheck`, `package-check`, `build`, `packaging` and `_wait-for-api`;
- `forecast.yaml` and Dependabot.

## Appendix B. Baseline and evidence

Measured on 2026-12-06 and 2026-12-07, on a clean clone of `a3c598f` with Python 3.12. † marks a result from a one-off review script outside the repository.

### B.1 Numbers milestone B must leave unchanged

| Item | Value |
|---|---|
| Lesson M1 | 2,091 rows in, 1,856 kept and 235 excluded. Excluded: 165 unfinished set patterns, 37 empty scores, 22 one-set scores, 5 malformed tokens, 3 four-set scores and 3 scores that disagree with the winner†. Content hash `2336bd8a…` |
| Lesson M3, mean development log loss | prevalence 0.69381, Elo 0.67036, untuned logistic 0.68092 |
| Lesson M4a | C = 0.016563962 |
| Lesson M4c (2021-09-01 to 2021-11-21: 369 matches, 9 non-empty weeks) | Elo 0.62609, tuned 0.62949. Candidate minus Elo: +0.00340, weekly bootstrap [+0.00019, +0.00547] |
| F01 replay | first-player probability ≈ 0.475945 |

### B.2 Baselines for later comparison

| Item | Value |
|---|---|
| Test suite: `tests` and the two `course/test_*.py` files | 474 passed in 850 s, 469 of them in `tests`, the set `just coverage` runs; ruff and ty clean |
| Course tests plus `test_settings.py` | 114 passed in 159 s; 90% branch coverage over the course modules |
| Code size | 3,281 legacy-only source lines, 1,891 course-only, 1,483 shared |
| Gate robustness | Cluster-robust t interval with 8 df: [+0.00040, +0.00639]†. The candidate is worse than Elo in 7 of 9 weeks† |
| Serving cost | 29.5 ms per forecast: 17.7 ms rebuilding ratings, 11.0 ms predicting† |
| Threads | 26, 33 and 34 forecasts/s with 1, 4 and 8 threads† |
| Blocking lab | A health probe waits ≈ 810 ms behind an `async def` handler that sleeps 1 s, ≈ 5 ms behind the `def` version, and ≈ 15 ms behind CPU-bound `def` work† |
| Upcoming fixture | 1756 v 6538, cutoff 2021-12-31: `InvalidReplay` |
| Coupling | A docstring edit in `features.py` gives "Forecast feature source differs at features.py." |
| Lesson text | 14 lessons, 10.5k words, 88 code blocks (982 lines), about 100 checks, 92 mentions of hashes or digests |
