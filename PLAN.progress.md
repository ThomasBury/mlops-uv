# Plan progress

Execution record for [PLAN.md](PLAN.md). The plan holds the approved requirements; this file holds the state of each milestone.

## A — Outline and decisions

Status: ready-for-review
Risk: low (set by the maintainer, 2026-12-07)
Depends on: none
PR unit: A

- **Base SHA / branch:** `main` at `a3c598f`; branch `docs/plan-milestone-a`. The first commit, `8c81700`, adds the approved plan; the milestone's work follows it.
- **Acceptance tests:** none; the low tier doesn't freeze acceptance tests.
- **Host and reviewer:** Claude Opus 5.5 hosts, at the session's max effort (the tier needs only the default). Codex reviews read-only, at medium effort.
- **Decisions settled (plan section 7):**
  - Decision 1 was answered from the source page on 2026-12-07: one CSV per season, 2021–2026, under CC BY 4.0. The 2022 file has the same 19 columns, and the course's selection gives 2,220 rows in 39 non-empty weeks.
  - The maintainer chose the defaults for decision 2 (launch on 2022-01-01 with ratings from 2021; 2022 as the holdout) and decision 3 (no penalty).
- **Checks run (command → exit code):**
  - Base `a3c598f`:
    - `just lint` → 0; `just format-check` → 0; `just typecheck` → 0.
    - `just coverage` → 0: 469 passed in 332 s; 91.58% total; 100% on the four gated files.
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
- **Review rounds:** pending.
- **Findings and dispositions:** pending.
- **Deviations for the maintainer to approve:**
  - The root `README.md` no longer promises "practice checkpoints". It's outside the files milestone A lists, but the phrase advertised the deleted tags.
  - The outline adds one requirement to milestone C: the preparation report counts exclusions by reason, because L1 quotes the breakdown. Appendix B.1 now marks that breakdown †, since it came from a review script.
- **Course tags:**
  - The 14 tags are backed up in `../mlops-uv-course-v1-tags.bundle`, next to the clone: 9,950,758 bytes, SHA-256 `ba870c5b895aaf01360350b1e82cfb5668a8ecb719d58e385775467abad0cae6`.
  - Restore them with `git fetch ../mlops-uv-course-v1-tags.bundle 'refs/tags/course-v1-*:refs/tags/course-v1-*'`.
  - Nine tag targets are also on the GitHub branch `docs/course-learner-checkpoints`. The bundle is the only copy of the other five (m2, m7, m8, m9a, m9b) once git prunes them.
- **Residual risks:**
  - The README's clone command follows `main` until release 0.5.0 exists. Milestone B should then pin the release, as section 2 requires.
  - Nothing yet stops a lesson from citing a ref that doesn't exist. Milestone G's fresh-clone job will.
  - M4b and M4c lost only sentences, so their commands weren't rerun.
- **Environment note:** the user quota on `/tmp` was full, so the checks ran with `TMPDIR` under `~/.cache`.
- **Commits / PR:** `8c81700`, `7ef1383`, `2cba6da` and this record. The PR isn't opened: that needs the maintainer.
- **Next action:** an independent review of the branch, then the maintainer's PR review.
