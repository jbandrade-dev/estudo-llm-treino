# CCP-0001: Incompatible provisional API changes R2 to R4 and migration for #16

| Field | Value |
| --- | --- |
| Addendum ID / version | CCP-0001, version 2 (owner decision) |
| Status | **ACEITO (accepted)** by the owner on 2026-11-26 (BRT); technical delta validation pending. |
| Scope | `experiments/04-optimization/reference/` only (issue #15, PR #30) |
| Contract affected | Local provisional format 0.1.0-provisional -> 0.2.0-provisional (PROVISIONAL_LOCAL_ONLY) |
| Baseline | R2 = `392647a` (head reviewed by REV15-R2) |
| Revisions covered | R3 = e17fd23; R4 = 99e00eec2fb79ededc3c00a355e964d5638208e2 (REV15-R4 technical PASS) |
| Decision owner | Human owner of the `jbandrade-dev` account (AGENTS.md, ADR index) |
| Merge gate | Owner acceptance recorded; independent delta review and CircleCI on the new SHA required. Human merge only. |

## 1. Governance position

- This document is an accepted, versioned local contract addendum, not a change to accepted ADR-0002 or ADR-0005. It records the owner's decision and does not itself authorize merge.
- `docs/CONVENTIONS.md` allows #11/#13/#15 to use "formato provisório próprio, explicitamente marcado, sem prometer compatibilidade". AGENTS.md says "Não … alterar contratos sem ADR", and ADR-0005 makes "alterações de contrato versionadas" a VALIDADO criterion. This record gives the owner a versioned, reviewable list of every incompatible change to this local provisional contract so a decision can be recorded. Per the ADR index, only the owner can record a decision. Merging does not accept anything.
- No new architecture is proposed. Everything below stays local to `experiments/04-optimization/reference/`. There is no interoperable manifest before #3/#5.
- Consumer evidence (REV15-R3): `git grep` at `e17fd23` found no tracked consumers of these symbols or of the package outside `reference/`. That does not prove there are no external consumers or no work in successor-issue worktrees (#16).

## 2. Owner decision (accepted 2026-11-26 BRT)

The human owner of jbandrade-dev explicitly accepted CCP-0001 as a versioned contract addendum and authorized the upgrade to 0.2.0-provisional, preserving scientific gates and without automatic merge. Recorded by the coordinator in https://github.com/jbandrade-dev/estudo-llm-treino/issues/15#issuecomment-7207368341.

The incompatible changes R3-C1..C6 and R4-C1..C4 are accepted for this local provisional contract. This version-only delta synchronizes the public constant, documentation, and version metadata in the 24 fixtures. All problem/solution payloads and expectations remain unchanged. The 120-digit precision, arithmetic domain, geometry, gates, and PROVISIONAL_LOCAL_ONLY status remain unchanged.

REV15-R4 technical approval applies to the source SHA above. The version delta requires regression tests, payload identity checks, CircleCI, and independent review before human merge. No fabrication or model promotion is authorized.

## 3. Incompatible changes R2 → R3 (`392647a` → `e17fd23`)

Source: the REV15-R3 compatibility review (comparison of `__init__.py` and README between R2 and R3) and the regression suite `tests/test_rev15_r2_findings.py`.

| # | Change | Previous behavior (R2) | New behavior (R3) | Who breaks |
| --- | --- | --- | --- | --- |
| R3-C1 | Removed public `Context` objects `EXACT_GEOMETRY_CONTEXT` and `RATIO_METRICS_CONTEXT` (REV15-R2-01) | Importable module/package attributes | `ImportError`/`AttributeError`. Every call to `exact_geometry_context()`/`ratio_metrics_context()` builds a fresh private context | Explicit imports of either symbol |
| R3-C2 | `UNIT_TO_MM` became a read-only `MappingProxyType` | Mutable `dict` (mutations could weaken conversion) | Assignment raises `TypeError`. Conversion reads private literal factors, so the table is documentary only | Code that mutates or extends the table |
| R3-C3 | `to_mm(value, unit)` requires a `Unit` member | Accepted plain strings such as `"mm"` | Raises `ContractValidationError` (`INVALID_UNIT`) for any non-`Unit` value, checked before the zero shortcut. Out-of-domain values raise `ContractValidationError` (`INVALID_DIMENSIONS`) | Callers passing strings |
| R3-C4 | Stricter direct dataclass validation (REV15-R2-03) | Some malformed dataclasses could reach set/map insertion or arithmetic | `ProblemSpec`/`SolutionSpec` types, `Unit` units, non-empty string IDs, tuple/list sequences of the right dataclass, non-`bool` int counts within caps, `Grain`/`CutOrientation` enums, and `bool` flags are all checked before geometry | Producers of loosely typed dataclasses |
| R3-C5 | `load_json_exact` can return `OversizedNumericLiteral` (REV15-R2-05) | Number tokens always became `int`/`Decimal`, or raised for huge ints | Tokens longer than 512 characters become `OversizedNumericLiteral(length)`, which the parsers reject | Generic consumers of loader output |
| R3-C6 | `validate_payload` precedence (REV15-R2-04) | Solution parse errors could be reported for an invalid problem | The problem is parsed and fully validated first. An invalid problem yields only its own violations, with empty metrics | Consumers asserting on mixed problem+solution diagnostics |

Additive, not breaking: structured huge-int diagnostics (`details["bit_length"]`), `MAX_NUMERIC_STRING_LENGTH`. Unchanged: the 24 fixture formats and verdicts, `exact_geometry_context()`/`ratio_metrics_context()` as functions, the 120-digit exact domain proof.

## 4. Incompatible changes R3 → R4 (this change set)

| # | Change | Previous behavior (R3) | New behavior (R4) | Who breaks |
| --- | --- | --- | --- | --- |
| R4-C1 | Isolated literal construction in `load_json_exact` (REV15-R3-01) | `Decimal(token)` ran in the **ambient** context. With `InvalidOperation` trapped, `validate_fixture_file` raised `decimal.InvalidOperation` for tokens like `1e9999999999999999999999999999`. Untrapped, it returned `NaN` and set the ambient `InvalidOperation` flag | Construction uses a fresh private context. Ambient traps are never consulted and flags never set. Unrepresentable tokens become `UnrepresentableNumericLiteral(length)` | Generic loader consumers (one more placeholder type); code catching `decimal.InvalidOperation` from the loader |
| R4-C2 | Literal exponent policy, `MAX_LITERAL_EXPONENT = 999999` | `"0e1000000"` (string or token) was accepted as `0`. `"1e1000000"` was rejected as `OUT_OF_ARITHMETIC_DOMAIN`. Library-unrepresentable strings were rejected as a generic "invalid numeric value" without a reason | A textual numeral whose construction signals, or whose stored exponent lies outside ±999999, is rejected with the field's code and `details["reason"] == "UNREPRESENTABLE_NUMERIC_LITERAL"`. This includes zero and both signs. The token and string paths produce identical reports | Inputs that wrote zero with an extreme exponent; assertions on the old reason/message |
| R4-C3 | Single canonical-ID policy (REV15-R3-02) | Parser: `strip()`ed IDs, so `" s1 "` was accepted as `"s1"`. Direct API: accepted padded IDs verbatim, so `"s"` and `" s "` were two distinct stock items that the parser rejected as duplicates | Parsers and direct API share one predicate: an ID must be a non-empty `str` equal to its own `strip()`. There is no normalization (no strip, case folding, or Unicode normalization). Applies to `problem_id`, `solution_id`, `sheet_id`, `part_id`, `sheet_instance_id`, `placement_id`, `cut_id`, and layout/placement references. Violations: `INVALID_CONTRACT` (`INVALID_CUT` for `cut_id`). Parser violations carry `details["reason"] == "NON_CANONICAL_ID"` | JSON producers emitting padded IDs (previously silently stripped); direct-API producers relying on padded IDs being distinct |
| R4-C4 | Violation message wording for IDs | "expected non-empty string" / "must be a non-empty string" | "expected/must be a non-empty string without leading/trailing whitespace" | Consumers matching message text (codes are the contract, messages are not) |

Additive: the public names `MAX_LITERAL_EXPONENT` and `UnrepresentableNumericLiteral`.

Unchanged by R4: 120-digit exact geometry precision and the REV15-R2 sufficiency proof (≤ 94 significant digits, ≥ 26 headroom). Literal construction does not round, and the exponent bound equals the existing context `Emin`/`Emax`. Also unchanged: the domain caps, ratio-metrics policy, all 24 fixtures and their expected verdicts/codes, the CLI interface and exit codes, and the problem-first precedence. Precedence now also holds when the failing token is inside the solution.

## 5. Proposed migration for #16 (solver successor)

1. **Identifiers.** Emit canonical IDs only. IDs are exact, case-sensitive strings with no leading or trailing whitespace. Do not rely on the validator to strip or normalize them. Apply Unicode normalization yourself, before emitting, if your source data needs it. Use the same string for a definition and every reference to it.
2. **Numerals.** Emit lengths as JSON numbers or strings within the existing canonical domain (absolute value <= 10^9 mm, <= 32 fractional digits in mm, <= 512 characters). The stored Decimal exponent (written exponent minus fractional digit count) must be within +/-999999, including for zero. Prefer plain decimal notation.
3. **Loader output.** If you consume `load_json_exact` output directly instead of passing it to `parse_problem`/`parse_solution`, handle `int`, `Decimal`, `OversizedNumericLiteral`, and `UnrepresentableNumericLiteral`, or reject the last two. Do not expect `decimal.InvalidOperation` from the loader.
4. **Direct API.** Construct dataclasses with `Unit`/`Grain`/`CutOrientation` members, `Decimal` mm values, tuples (or lists) of the proper dataclasses, and non-`bool` ints. Call `to_mm(value, Unit.X)`, not `to_mm(value, "x")`.
5. **Decimal contexts.** Do not import or mutate validator context objects (there are none). Wrap your own arithmetic in your own contexts. Validator verdicts do not depend on the ambient context, and validator calls never modify it.
6. **Diagnostics.** Use ViolationCode as the primary key; details.reason is optional. NON_CANONICAL_ID is supplied by the parser, not required from direct APIs. Do not depend on message text. Invalid problems take precedence over solution diagnostics.
7. **Version pinning.** Record report.contract_version and the exact validator Git SHA with each #16 artifact. Pin 0.2.0-provisional only after the version delta is independently reviewed. The previous 0.1.0-provisional label covered incompatible revisions.

## 6. Evidence and verification before merge

- Regression suites: `tests/test_rev15_exact_arithmetic.py`, `tests/test_rev15_r2_findings.py`, `tests/test_rev15_r3_findings.py` (R3-01: tokens/strings, zero/sign/extreme, traps on/off, ambient flags, problem-first precedence, CLI; R3-02: parser/direct-API parity for every ID slot and reference, the reviewer's aliased-stock reproduction, case and internal-whitespace identity).
- CLI: `validate-fixtures fixtures/` must still report 24/24 matched.
- Test runs and the focal re-review of the new SHA are done by the coordinator. REV15-R4 recorded 87/87 tests, 24/24 fixtures, 11/11 prior mutations and 6/6 infeasibility proofs on the reviewed R4 SHA. The version delta must be verified separately.
