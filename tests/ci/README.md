# CI CPU & Basic Scientific Audit (`tests/ci/`)

Implemented for EngMath Issue #4 (base SHA `ca6c960a3c8469acec80e4b5c95056f99aaa5041`).

## Scope

- **CPU-only, zero additional secrets, Python + PyYAML** CI tooling and verification tests.
- Workflow definition: `.circleci/config.yml`.
- Runs existing `unittest` suites, discovers and runs new slice tests when present (`tests/<slice>/`, `experiments/*/tests/`, `harness/tests/`, `infrastructure/**/tests/`), and runs CI self-tests (`tests/ci/`).
- Runs basic scientific & governance audits:
  - Workflow policy audit (`ci_audit_policy.py`): no secrets, no remote notebook push triggers, CPU-only runners, bounded timeouts, no contexts or additional credentials, no auto-publishing, and high-precision repository secret scan.
  - Documentation link integrity (`ci_audit_links.py`): offline local relative link validation across Markdown files.
  - Provisional manifest & scientific audit (`ci_audit_manifests.py`): provisional JSON parsing (rejecting `NaN`/`Infinity`), hash integrity verification, canonical `CONVENTIONS.md` vocabulary checks, and scientific guardrails (no holdout training, no gold mutation, no automated fabrication).

## Provisional Notice (per `docs/CONVENTIONS.md`)

Fixtures in `tests/ci/fixtures/` and the report/manifest schema tags (`0.1-provisional`) are explicitly provisional for Wave 1 bootstrap prior to canonical harness schemas (#3) and dataset/manifest contracts (#5). They do not promise forward compatibility with future canonical schemas.

## Reproducible Local Commands

Run all CI audits and unit tests on CPU:

```bash
python tests/ci/ci_runner.py --mode all
```

Run only the CI test suite (including injected-failure tests):

```bash
python -m unittest discover -s tests/ci -p "test_*.py" -v
```

Inspect the retained experimental CPU dependency resolver (not used by the current CircleCI job) without installing anything:

```bash
python tests/ci/ci_install_deps.py --dry-run
```

## REV04 hardening

The bootstrap CircleCI job is an exact configuration allowlist, not a sandbox or
an independent enforcement boundary. A change to the config or auditor requires
independent review. The runner fails all-skipped targets and nonconforming
*_test.py filenames, reports executed/skipped counts, and distinguishes actual
parent environment values from test-subprocess guards. Partial skips are visible;
future slices must declare compatible CPU dependencies and reviewers must verify
their intended coverage. Manifest and secret audits remain provisional, not a
complete canonical validator or DLP scanner.

Legacy GitHub Actions parsing is retained for regression tests only; it is not a permitted CI provider. The current bootstrap installs only the pinned requirements in this directory. Required status checks remain procedural until branch protection is verified and enabled.
