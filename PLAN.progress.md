# Plan progress

Execution record for [PLAN.md](PLAN.md). The plan holds the approved requirements; this file holds the state of each milestone.

## A — Outline and decisions

Status: ready-for-review: the maintainer approved merging without the Codex review on 2026-12-08 (see deviations)
Risk: low (set by the maintainer, 2026-12-07)
Depends on: none
PR unit: A

- **Base SHA / branch:** `main` at `a3c598f`; branch `docs/plan-milestone-a`. The first commit, `8c81700`, adds the approved plan; the milestone's work follows it.
- **Acceptance tests:** none; the low tier doesn't freeze acceptance tests.
- **Host and reviewer:** Claude Opus 5.5 hosts, at the session's max effort (the tier needs only the default). Reviewers: the Codex CLI, read-only at medium effort (round 1); Codex on GitHub and CodeRabbit (rounds 2–4). Codex never reviewed: every request hit its usage limit.
- **Decisions settled (plan section 7):**
  - Decision 1 was answered from the source page on 2026-12-07: one CSV per season, 2021–2026, under CC BY 4.0. The 2022 file has the same 19 columns, and the course's selection gives 2,220 rows in 39 non-empty weeks.
  - The maintainer chose the defaults for decision 2 (launch on 2022-01-01 with ratings from 2021; 2022 as the holdout) and decision 3 (no penalty).
- **Checks run (command → exit code):**
  - Base `a3c598f`:
    - `just lint` → 0; `just format-check` → 0; `just typecheck` → 0.
    - `just coverage` → 0: 469 passed in 332 s; 91.58% total; 100% on the four gated files. It runs `tests` only; Appendix B.2's 474 adds the five tests in `course/test_m8_replay.py` and `course/test_m9_registry.py` (counts confirmed with `pytest --collect-only`).
  - Head `7729d7f`, the same four checks:
    - all four → 0;
    - coverage: 469 passed in 389 s, with the same totals.
    - The branch changes only Markdown files, and its diff adds no skips, xfails, `noqa`, `type: ignore` or relaxed thresholds. No test reads the edited lessons or READMEs.
    - Later commits change only this file and PLAN.md's text: one row of Appendix B.2 and the five review fixes below.
  - Head `d8fe1bc`:
    - the same four checks → 0; 469 passed; the tracked files are unchanged afterwards.
    - CI on the pull request: all six checks pass (Python 3.10 and 3.11, Python 3.12 static checks and full suite, Docker build and authenticated smoke, the forecast replay, CodeRabbit).
  - Head `36e0480`: the same four checks → 0, 469 passed, tracked files unchanged; CI: all six pass.
  - Head `0a0f6db`: the same four checks → 0, 469 passed, tracked files unchanged; CI: all six pass.
  - Fresh clone of the GitHub repository, then the branch fetched without tags:
    - The course README's clone block → 0. The clone has no `course-v1-*` tags.
    - M0, all three blocks:
      - block 1 → 1, the assertion failure the lesson expects;
      - the learner's fix → 0;
      - block 2 (ruff, pytest) → 0;
      - block 3 → 0, with the three replays matching the lesson's table: 0.5, 0.7, and 0.30000000000000004 for (P02, P01).
    - M1–M4a, setup blocks, each from a fresh shell:
      - M1 → 0: 2,091 rows in, 1,856 kept, 235 excluded, content hash `2336bd8a…`.
      - M2 → 0 and M3 → 0.
      - M4a → 0: mean development log loss 0.69381 (prevalence), 0.67036 (Elo), 0.68092 (untuned logistic).
    - `git status` in the clone is clean afterwards.
  - Local tags:
    - `git bundle verify` → 0; a restore into an empty repository reproduced all 14 refs and objects.
    - `git tag -l 'course-v1-*'` is empty after `git tag -d`.
- **Pre-existing failures:** none.
- **Review rounds:**
  - Round 1, at `7729d7f`: Codex 0.174.0 (`codex exec -s read-only -c model_reasoning_effort=medium`) exited 1 after 27 s without reviewing. Its log says "You've hit your usage limit … try again at Dec 10th, 2026 9:50 AM." No paid credits were used.
  - Round 2, at `d8fe1bc`: the maintainer ran `/oss-pr` on 2026-12-07, which authorizes the push and the pull request, so the review moved there.
    - Codex on GitHub answered both the automatic review and `@codex review` with "You have reached your Codex usage limits for code reviews." It didn't review. No credits were added.
    - CodeRabbit reviewed all 11 files and found four minor issues, all in PLAN.md's requirements for later milestones.
  - Round 3, at `36e0480`, the fixes:
    - Codex on GitHub hit the same usage limit.
    - CodeRabbit resolved findings 2 and 4. It left the threads for findings 1 and 3 open but outdated, and found one major issue (finding 5).
  - Round 4, at `0a0f6db`, the fix for finding 5:
    - Codex on GitHub hit the same usage limit, and a retry of the Codex CLI review on 2026-12-08 failed with the same message.
    - CodeRabbit generated no actionable comments and rated the merge risk minimal. All five threads are resolved.
- **Findings and dispositions** (CodeRabbit; line numbers as of the reviewed commit; all confirmed and fixed in PLAN.md):
  1. B, `docker-smoke` (line 106): keeping the `/app`-contents check would fail the forecast image. The check requires `/app` to hold only `.venv` (`justfile:383`), and the image adds `/app/forecast` (`Dockerfile:54`). The plan now expects both entries.
  2. E, minimum bar (line 251): "the holdout" doesn't say which fixtures a later candidate is scored on. Read as C's holdout, it would score a candidate trained through 2022 on its own training data, and the holdout is spent after one use. The bar now uses fixtures after the candidate's own training cutoff.
  3. E, binding the approval (line 254): re-reading the alias and then moving it leaves a window, so two promotions approved against the same champion could both pass. That breaks goal 2. `promote` now holds a lock from the re-read to the move, and the done-when criteria refuse the second of two such promotions.
  4. G, pilot thresholds (lines 347–348): "two of three" says nothing about a pilot of two, which the plan allows. The thresholds now read "at least two learners (both, in a pilot of two)".
  5. E, first champion (line 251 at `36e0480`; major): nothing defines the course registry's first champion.
     - C's ladder includes Elo, and its selection rule keeps the simpler model, so C can select Elo; the risk table also accepts a model that fails the gate.
     - Today the prerequisite builder seeds the champion through a synthetic approval (`course/build_prerequisites.py:73-78`, `course/m9_rehearsal.py:55`), which E's task 3 forbids.
     - Fix: Elo is the first champion by rule. The builder seeds it, and E's done-when criteria check that. If no candidate passes, Elo stays champion.
- **Deviations for the maintainer to approve:**
  - The root `README.md` no longer promises "practice checkpoints". It's outside the files milestone A lists, but the phrase advertised the deleted tags.
  - The outline adds one requirement to milestone C: the preparation report counts exclusions by reason, because L1 quotes the breakdown. Appendix B.1 now marks that breakdown †, since it came from a review script.
  - Appendix B.2 now names the test set behind its count of 474. No requirement changes.
  - The five review fixes change requirements of milestones B, E and G (see findings).
  - No other-provider review: Codex's usage limit runs until 2026-12-10, and the maintainer approved merging on CodeRabbit's review alone (2026-12-08).
- **Course tags:**
  - The 14 tags are backed up in `../mlops-uv-course-v1-tags.bundle`, next to the clone: 9,950,758 bytes, SHA-256 `ba870c5b895aaf01360350b1e82cfb5668a8ecb719d58e385775467abad0cae6`.
  - Restore them with `git fetch ../mlops-uv-course-v1-tags.bundle 'refs/tags/course-v1-*:refs/tags/course-v1-*'`.
  - Nine tag targets are also on the GitHub branch `docs/course-learner-checkpoints`. The bundle is the only copy of the other five (m2, m7, m8, m9a, m9b) once git prunes them.
- **Residual risks:**
  - The README's clone command follows `main` until release 0.5.0 exists. Milestone B should then pin the release, as section 2 requires.
  - Nothing yet stops a lesson from citing a ref that doesn't exist. Milestone G's fresh-clone job will.
  - M4b and M4c lost only sentences, so their commands weren't rerun.
- **Environment note:** the user quota on `/tmp` was full, so the checks ran with `TMPDIR` under `~/.cache`.
- **Commits / PR:** `8c81700`, `7ef1383`, `2cba6da` and the commits of this record, in pull request #52 from `docs/plan-milestone-a` to `main`. No version bump: release 0.5.0 ships once A and B are both merged (plan, section 3).
- **Next action:** merge pull request #52, then start milestone B.
