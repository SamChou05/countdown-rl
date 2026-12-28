# Phase 2 · Verify coding tasks across repositories

**25 distinct PRs across three repositories** passed the verification matrix. The [inventory](inventory.json) records the exact revisions, license metadata, test profile, scope and counts for each one. The target was 500. The local machine slept during the requested eight-hour window. The 19 pilot tasks were already verified at the deadline. Six additional tasks passed while completing the interrupted integration checks after wake.

| Project | Verified PRs | Reproduced failing test IDs across tasks | What ran |
| --- | ---: | ---: | --- |
| more-itertools | 19 | 37 | Original pilot unittest suite, excluding the same three thread stress tests |
| SQLGlot | 3 | 3 | Every changed dialect test module, via unittest |
| packaging | 3 | 8 | Every changed supported test module, via pytest |
| **Total** | **25** | **48** | One task per merged PR |

The newer profiles run selected modules. They do not establish whole-project compatibility. For [SQLGlot #9679](https://github.com/tobymao/sqlglot/pull/9679), the Spark test module ran 35 tests. One failed on the pre-fix implementation with the updated tests. All 35 passed after the fix. The original tests passed on both versions. [SQLGlot #9687](https://github.com/tobymao/sqlglot/pull/9687) failed the last check and was rejected. A separate BigQuery probe required an unavailable dependency, so that module is outside the profile.

The packaging profile normalizes `src/packaging` to `packaging` in the solver view. Use the paths in the public snapshot for patches. The stored `source_dir` field records the upstream prefix. GitHub returned `NOASSERTION` for the packaging license identifier. Check the upstream license files before redistributing any source.

## Reproduce the inventory

Use the prerequisites from the [pilot](README.md). Build the separate pytest image from pinned, hash-checked wheels. The build needs network access. Every test container runs offline.

```bash
uv sync --locked
docker pull python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
docker build -t "prlab-pytest:$(shasum -a 256 configs/prlab-pytest.Dockerfile | cut -d' ' -f1)" - < configs/prlab-pytest.Dockerfile
uv run python -m prlab mine --pilot --jobs 3
uv run python -m prlab.scale --projects sqlglot --pr 9686 9679 9666 9687
uv run python -m prlab.scale --projects packaging --pr 1656 1554 1531
uv run python -m prlab.scale --inventory-only
```

For a clean reproduction, pass the same fresh `--root` directory to each Python module before its subcommand or options. Check the regenerated `phase2/inventory.json` against the [committed inventory](inventory.json). Older history can move outside the first-parent discovery window over time.

## Continue a batch

```bash
uv run python -m prlab.scale --target 500 --max-attempts 900 --jobs 4 --minutes 480
```

This command starts a new local batch. It stops submitting work at the first limit, then lets outstanding jobs finish. It uses wall time, including time asleep. The machine and Docker need to stay available. Run one collector per root. Use an authenticated GitHub CLI for large batches. A fresh candidate typically costs two GitHub API calls and leaves two cached source snapshots. The collector stops below 5 GiB free or after repeated infrastructure errors.

The [history reader](../../prlab/history.py) scans up to 5,000 first-parent commits per public repository from a bare Git store. It recognizes GitHub merge and squash conventions. Before qualification, it verifies public merged status, commit identity, parentage and Python changes. It extracts bounded regular Python files from Git objects without executing project setup. The [collector](../../prlab/scale.py) rotates across the three project profiles, filters change sets, and submits eligible PRs to the same four checks as the pilot.

At the initial scan, 870 SQLGlot, 51 packaging and 24 more-itertools PRs matched the local history, topic and module filters. These preliminary figures include overlap with the inventory. A candidate can still fail the GitHub metadata checks, require missing data, or fail to reproduce. Each verified task retains the complete before and after test IDs and skip lists in its local receipt.

Verified tasks and prior rejections are skipped on resume. Use `--retry-rejected` to revisit rejections after improving a profile. Infrastructure failures remain retryable. Local records are under `runs/prlab/phase2/attempts/`. Only metadata and code are committed.

Run `PRLAB_DOCKER_TESTS=1 uv run pytest -q` to include live sandbox smoke tests. As a separate grading check, the reference patches for packaging #1656 and SQLGlot #9679 were applied to their public snapshots through the candidate grader and passed both test suites.
