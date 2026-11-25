"""Loader and guardrail validator for local provisional beam fixtures (Issue #13).

Per docs/CONVENTIONS.md, these fixtures use an explicitly marked local
provisional format without compatibility guarantees until contracts #3/#5
are established. Do NOT publish as an interoperable manifest.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from .euler_bernoulli import BeamSpec
from .hypotheses import PROVISIONAL_FORMAT_VERSION


DEFAULT_FIXTURE_PATH = (
    Path(__file__).resolve().parent / "data" / "provisional_beam_cases.json"
)


@dataclass(frozen=True)
class ValidCaseFixture:
    """Provisional valid benchmark case paired with expected analytical summaries."""

    spec: BeamSpec
    split: str
    expected: Mapping[str, float]


@dataclass(frozen=True)
class BlockedCaseFixture:
    """Provisional negative fixture expected to be BLOCKED by domain guards."""

    spec: BeamSpec
    expected_violation_codes: tuple[str, ...]


@dataclass(frozen=True)
class ProvisionalFixtureBundle:
    """Loaded provisional fixture payload with file SHA-256 and guard metadata."""

    source_path: Path
    sha256: str
    metadata: Mapping[str, Any]
    default_grids: Mapping[str, Any]
    valid_cases: tuple[ValidCaseFixture, ...]
    blocked_cases: tuple[BlockedCaseFixture, ...]


def compute_file_sha256(path: Path = DEFAULT_FIXTURE_PATH) -> str:
    """Compute SHA-256 hex digest of a fixture file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _spec_from_entry(entry: Mapping[str, Any]) -> BeamSpec:
    return BeamSpec(
        length_m=float(entry["length_m"]),
        youngs_modulus_pa=float(entry["youngs_modulus_pa"]),
        moment_of_inertia_m4=float(entry["moment_of_inertia_m4"]),
        distributed_load_n_per_m=float(entry["distributed_load_n_per_m"]),
        width_m=None if entry.get("width_m") is None else float(entry["width_m"]),
        height_m=None if entry.get("height_m") is None else float(entry["height_m"]),
        material_tag=str(entry["material_tag"]),
        case_id=str(entry["case_id"]),
        notes=str(entry.get("notes", "")),
    )


def load_provisional_fixtures(
    path: Path = DEFAULT_FIXTURE_PATH,
) -> ProvisionalFixtureBundle:
    """Load and verify provisional fixture metadata and case specifications."""
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes.decode("utf-8"))

    # Enforce provisional & safety metadata guardrails.
    if payload.get("schema_status") != "PROVISIONAL_LOCAL_ONLY":
        raise ValueError("Fixture must declare schema_status='PROVISIONAL_LOCAL_ONLY'.")
    if payload.get("format_version") != PROVISIONAL_FORMAT_VERSION:
        raise ValueError(
            f"Unexpected fixture format_version: {payload.get('format_version')!r}."
        )
    if payload.get("interoperable_manifest") is not False:
        raise ValueError("Provisional fixture must set interoperable_manifest=false.")
    if payload.get("mdf_applicable") is not False:
        raise ValueError("Fixture must set mdf_applicable=false.")
    if payload.get("structural_certification") is not False:
        raise ValueError("Fixture must set structural_certification=false.")
    if payload.get("fabrication_authorized") is not False:
        raise ValueError("Fixture must set fabrication_authorized=false.")

    valid_cases = tuple(
        ValidCaseFixture(
            spec=_spec_from_entry(item),
            split=str(item["split"]),
            expected={k: float(v) for k, v in item["expected"].items()},
        )
        for item in payload["valid_cases"]
    )
    blocked_cases = tuple(
        BlockedCaseFixture(
            spec=_spec_from_entry(item),
            expected_violation_codes=tuple(str(c) for c in item["expected_violation_codes"]),
        )
        for item in payload["blocked_cases"]
    )

    metadata = {
        "schema_status": payload["schema_status"],
        "format_version": payload["format_version"],
        "issue": payload["issue"],
        "interoperable_manifest": payload["interoperable_manifest"],
        "compatibility_guarantee": payload["compatibility_guarantee"],
        "structural_certification": payload["structural_certification"],
        "fabrication_authorized": payload["fabrication_authorized"],
        "mdf_applicable": payload["mdf_applicable"],
        "units": payload["units"],
        "sign_convention": payload["sign_convention"],
    }

    return ProvisionalFixtureBundle(
        source_path=path,
        sha256=digest,
        metadata=metadata,
        default_grids=dict(payload["default_grids"]),
        valid_cases=valid_cases,
        blocked_cases=blocked_cases,
    )
