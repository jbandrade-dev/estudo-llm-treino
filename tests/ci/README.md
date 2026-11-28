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

Run all CI audits and unit tests on CPU (default `evidence_mode: git-snapshot`;
fails if audited manifest paths are dirty, staged-only or untracked):

```bash
python tests/ci/ci_runner.py --mode all
```

While editing locally, audit work tree bytes and get dirty/untracked paths as
warnings instead. The report then says `evidence_mode: local-diagnostic` and
always `snapshot_verified: false` / `snapshot_commit: null` (even on a clean
tree), and it is not evidence for a commit:

```bash
python tests/ci/ci_runner.py --mode all --local-diagnostic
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

## Issue #27 hardening (REV04 follow-up)

**Status: provisional diagnostic.** `audit:manifests-scientific` does not certify
manifest integrity (`certifies_integrity: false` in its report). It must not be
used as the gate for real #3/#5 manifests until #27 is closed with M3 proven
and an independent review. See [DECISOES.md](../../DECISOES.md).

### File inventory (manifests and secret scan)

- In a git work tree: every tracked file, including files under `env/`,
  `build/`, `dist/`, `venv/`, `.venv/`, `node_modules/` and
  `tests/ci/fixtures/`, plus untracked, non-ignored files outside those
  directories (`git ls-files`).
- Without a usable git work tree (`file_inventory: filesystem-walk-all`): every
  file except VCS metadata and `__pycache__` bytecode. This fails closed and
  may scan local virtualenvs.
- Tracked paths deleted from the work tree, or not of their tracked type (a
  regular file replaced by a directory), are never omitted silently. The
  secret scan lists them in `tracked_missing_not_scanned` with a warning,
  because their index bytes are not scanned. In the manifest audit such a
  tracked candidate fails in both modes (R27-3, R27-R2-01).

### Git evidence: index, HEAD and work tree (R27-1/R27-3, R27-R2-01/02/04)

The audit always reads **work tree bytes**. Git is consulted only to prove
whether those bytes are the HEAD snapshot. The proof does not use `git diff`,
which trusts `assume-unchanged`/`skip-worktree` flags and applies EOL filters:

- Inventory: every manifest/JSON candidate of `git ls-tree -r HEAD` and of
  the index (`git ls-files --stage`) is checked whether or not it exists on
  disk, together with the audited work tree paths and verified artifacts
  (`snapshot_paths_checked`).
- Per path: tracked and in HEAD, a regular file blob in HEAD (mode
  `100644`/`100755`), index entry equal to HEAD (mode and object id), no
  `assume-unchanged`/`skip-worktree` flag (rejected even if the bytes are
  identical), a regular file in the work tree (not absent, not a directory,
  not a symlink), and **raw work tree bytes equal to the raw HEAD blob**
  (`git cat-file blob`, no filters, replace refs disabled).
- EOL: a difference only in CRLF/LF is reported as such ("only in line
  endings") and still fails the snapshot, because the audit read converted
  bytes, not the blob. On Windows checkouts with `core.autocrlf=true`, use
  `--local-diagnostic` or an LF checkout; CircleCI (Linux) checks out raw
  blobs.
- `snapshot_verified: true` (with `snapshot_commit`) is emitted **only** in
  `evidence_mode: git-snapshot` when no path has an issue. It covers
  `snapshot_paths_checked`, not the whole tree. In `local-diagnostic` it is
  always `false`/`null`; `snapshot_issues` there are informational warnings
  and an empty list is not a snapshot claim.
- `git_head` is HEAD even when the snapshot is not verified; it is not a
  claim that the audited bytes belong to that commit.
- `evidence_mode: git-snapshot` (runner default, CircleCI) fails on any
  `snapshot_issues` (including no git index and unborn HEAD).
  `local-diagnostic` (`--local-diagnostic`, and the `audit_manifests()`
  default) reports them as warnings.
- Artifacts: `verified-git-blob` means the staged blob bytes (`git_blob`)
  hash to the declared SHA-256 (`git_state`: `clean` or `dirty`).
  `verified-local` means only the work tree bytes were hashed (`git_state`:
  `untracked`, `index-blob-mismatch`, `no-git-index` or `tracked-list-only`).
- `must_exist_in_git: true` requires a git index entry whose blob matches the
  declared digest, in both modes. Untracked files, a blob with other bytes
  (even if the work tree matches), or a tree without a git index fail.
- Tracked manifest/JSON candidates absent from disk or replaced by a
  directory fail in both modes and are listed in
  `tracked_missing_from_worktree`.
- Snapshot issues also cover candidates deleted from the index but still in
  HEAD (`git rm`), and artifacts declared external that are absent from disk
  while HEAD, the index (any mode) or a conflict holds content at their path,
  including after a staged `git rm`, as a directory in git or with another
  case (R27-R3-01). Those git paths join `snapshot_paths_checked`, the entry
  gets `git_state: held-by-git` with `git_paths`, and a warning records the
  discrepancy in both modes. In all these cases git holds bytes that the
  audit did not read. Only an external path that git does not hold is truly
  external (`git_state: absent-from-git`) and does not affect the snapshot.
- Limitation: text artifacts are hashed as raw bytes. On checkouts with EOL
  conversion the work tree bytes can differ from the blob, so mark such files
  `-text` in `.gitattributes`. SHA-1 collisions, object database tampering,
  custom filters and concurrent edits during the audit are out of scope.

### Manifest classification

Candidates: `*.json`/`*.jsonl` (and the unsupported formats below) whose name
contains `manifest` or that live under any `manifests/` directory
(case-insensitive).

- **JSON Schema definition**: the name ends in `.schema.json` **and** `$schema`
  is a json-schema.org meta-schema (draft-04..2020-12). It is audited
  schema-aware: keyword structure, case aliases of guarded property names,
  flags whose schema allows only `true` (or uses `const`/`default` true), and
  true flags embedded in `default`/`const`/`enum`/`examples`. Unknown keywords
  are audited as instance content. Either signal on its own (suffix without
  meta-schema, or meta-schema without suffix) fails, and the file is also
  audited as an instance.
- **Instance**: classified as `instance:provisional` (`provisional: true` or a
  `schema_version` containing `provisional`), `instance:canonical-claimed`
  (other `schema_version` or `$schema`) or `instance:unclassified`.
  Contradictory `provisional`/`schema_version` pairs fail. Canonical-claimed
  instances get the same provisional checks; they are **not** validated
  against #3/#5 contracts here.
- Instance checks (M3): strict JSON with duplicate keys rejected at any depth;
  scientific/governance flags, `provisional`, `external` and
  `must_exist_in_git` must be JSON booleans; hash maps hold full SHA-256
  strings or artifact entries; `sha256`, `*_sha256`, `*_hash` and
  `config_hash` must be full SHA-256, in any case/separator spelling
  (`datasetHash`, `model-sha256` and `ConfigSHA256` are checked too; a word
  boundary must be visible, so `DATASETHASH` is not recognized). Only the
  listed map keys are treated as hash maps; `commit`/`base_sha`/`git_sha` must be full 40/64-hex object
  ids; non-external artifacts must exist and match; guarded keys must use the
  exact canonical spelling (case, separator and camelCase aliases fail, as do
  case-insensitive key collisions).
- Artifact integrity: every item of an `artifacts` list/object must be an
  entry with `path` and `sha256`. An object pairing `path` with another digest
  key (`hash`, `digest`, `checksum`, `*_sha256`, and every `*_hash` spelling
  such as `datasetHash` or `config_hash`) but no `sha256` fails, because it
  would not be verified (R27-R2-03). A hash of another object (dataset,
  config) belongs beside the object that names `path`, where it is
  format-checked only. An artifact `path` with a component (split on `/` and
  `\`) ending in an ASCII `.` or space, such as `payload.bin.`,
  `payload.bin ` or `payload./part.bin`, fails before any filesystem lookup or
  external classification, in both modes and on every platform: Windows
  resolves it to another name that git does not record (R27-R4-01). It is
  never stripped. Bare `.` segments stay accepted. A locally verified
  artifact must also be in the audited file inventory with exact case. A file that is untracked and
  ignored, under an excluded directory, or referenced with different case (which
  passes on Windows) fails, because a clean Linux checkout would not
  reproduce it.
- Report evidence: `artifact_checks` lists each entry as `verified-git-blob`
  (staged blob and work tree bytes match), `verified-local` (only work tree
  bytes recomputed and matched) or `external-unverified` (declared external
  and absent, so the hash is format-checked only). Totals are in
  `artifacts_verified_git_blob` / `artifacts_verified_local` /
  `artifacts_external_unverified`. A PASS with zero verified artifacts proves
  no file integrity.
- Schema definitions additionally fail when a flag property explicitly
  declares a non-boolean `type`/`const`/`enum`/`default`, `examples` other
  than `false`, or when annotation keywords (`title`, `description`,
  `required`, ...) hold malformed objects/arrays (also audited as instance
  data). The flag context carries into `allOf`/`anyOf`/`oneOf`/`then`/`else`,
  so any branch allowing `true` or a non-boolean fails. It does not carry into
  `not` (inverted polarity) or `if` (a condition), so `{"not": {"const":
  true}}` passes. Concrete data in `default`/`const`/`enum`/`examples` must
  spell guarded keys canonically and hold flags as `false`. Known false
  negatives: `$ref` is not resolved, `not` is not interpreted (`{"not":
  {"const": false}}` passes), and hashes, vocabularies and artifact paths in
  examples are not checked. This is not schema certification; #3 owns
  canonical schema validation.
- JSONL manifest candidates (same rule as JSON): every record is audited as an
  instance. Other JSONL under `reports/` is strict-JSONL only.
- **YAML policy (M13)**: manifest candidates in `.yaml`, `.yml`, `.toml`,
  `.json5` or `.jsonc` fail as unsupported formats. No YAML manifest format
  is defined here; adopting one belongs to the #3/#5 contracts.
- **Negative inputs versus evidence**:
  `tests/ci/fixtures/invalid_run_manifest.provisional.json` is the only
  manifest whose findings are not reported (`NEGATIVE_MANIFEST_FIXTURES`). The
  audit re-inspects it and fails if it ever passes. Every other manifest under
  a `tests/**/fixtures/` directory is labelled `test-input` in
  `manifest_roles`, and everything else is labelled `evidence-candidate`. The
  label is informational and never exempts a file. `evidence_candidates_checked`
  counts non-schema evidence candidates. If it is 0, the run audited only test
  inputs and schemas.
- Known gaps for #3/#5 cross audits: JSON test inputs whose names do not
  match the candidate patterns are not audited as manifests (they are invisible,
  not exempted). The auditor does not check required fields or
  `additionalProperties`, so a #3/#5 negative fixture that is invalid only
  under its own contract can PASS here. That PASS is neither evidence that the
  fixture is valid nor a defect of #3/#5. A #3/#5 negative fixture that fails
  here must be renamed out of the candidate patterns or added to
  `NEGATIVE_MANIFEST_FIXTURES` in a reviewed change.

### Secret scan (M4)

High-confidence patterns plus Kaggle 32-hex keys, flagged only in context
(`KAGGLE_KEY=`/`KAGGLE_API_TOKEN=` assignments, or a kaggle.json-style
`"key"` in a file mentioning Kaggle or `"username"`). Files above 2 MB are
scanned and listed in `large_files_scanned`. Files above 32 MB fail. Binary
and non-UTF-8 files are scanned through a latin-1 view, and UTF-16 with a
BOM is decoded. Fixtures are scanned. A synthetic sample is accepted only
when the SHA-256 of the exact token is listed for that fixture path in
`SYNTHETIC_SECRET_FIXTURE_ALLOWLIST`. That list is currently empty, and
private key blocks are never allowlisted. Findings report only path, line and
pattern label.

### Test discovery convention (N1/N2)

- A Python file is "test-like" if its stem starts with `test` or contains a
  `test`/`tests` token (`x_tests.py`, `foo_test.py`, `Test_Foo.py`,
  `tests.py`). Test-like files must match `test_<identifier>.py` exactly
  (lowercase `.py`), anywhere outside excluded directories. Helpers must not
  look test-like (`testing_utils.py` is flagged; `latest.py` is not).
- Conforming `test_*.py` files outside the discovered targets (`tests/`,
  repo root, `engmath/`, `scripts/`, `experiments/*/`, `harness/`,
  `infrastructure/`) fail as `undiscovered`.
- Counts per target: `tests_run`, `tests_skipped`, `tests_executed`,
  `tests_expected_failures`, `tests_unexpected_successes`, `tests_positive`.
  A target passes only with `tests_positive > 0`, so targets made only of
  skips or `expectedFailure` fail. The non-empty guard sums `tests_positive`.
- Per module (R27-6): `details.modules` maps each expected `test_*.py` of the
  target to unittest tests `collected` and `positive` (passed). Every module
  needs at least one passing test unless it is declared, with a reason, in
  `TEST_MODULES_WITHOUT_POSITIVE_TESTS` (currently empty). This catches a
  `load_tests` hook that returns an empty suite, pytest-only modules, and
  modules that are skipped as a whole (`details.load_problems`) or have every
  test skipped, even when a sibling module passes. Tests are attributed to
  the module that defines their `TestCase` class. This is accounting, not a
  sandbox. Test code can still weaken itself, and reviewers must check
  intended coverage.

### Real coverage (B4) and residual items

- Covered: the checks listed above. Not covered: canonical #3/#5 schema
  validation, `$ref` resolution, vocabulary enums inside schemas, Unicode
  confusables beyond NFKC/casefold, secret formats outside the listed
  patterns, and tests in excluded directories.
- `ci_install_deps.py` and `audit_workflow_file` (GitHub Actions parser) are
  not used by the CircleCI job or by `audit_ci_policy`; they exist only for
  their own tests (B2) and are candidates for removal in a reviewed change.
- `requirements.txt` pins versions but not hashes. `numpy` is not imported by
  any Python file in this tree and is kept only for future slices. **B4
  blocker**: `--require-hashes` needs the exact wheel/sdist SHA-256 for the
  CircleCI platform (`cimg/python:3.11.14`, linux x86_64). Those hashes can
  only be obtained from PyPI or by `pip download`/`pip hash` on that platform.
  This session had no network or installs, so no hashes were added (none were
  invented). See DECISOES.md D-27-07.
- `python scripts/kaggle_ops.py selftest` re-runs `unittest discover -s tests`,
  so `tests/ci` executes twice in CircleCI (I2). This is accepted because the
  selftest also verifies offline Kaggle packaging; see DECISOES.md.
