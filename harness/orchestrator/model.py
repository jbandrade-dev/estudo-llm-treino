"""Dados lidos do GitHub (imutáveis). Nada aqui decide estado."""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass(frozen=True)
class Comment:
    id: int
    user: str
    created_at: str
    updated_at: str
    body: str


@dataclass(frozen=True)
class Issue:
    number: int
    title: str
    body: str
    state: str  # "open" | "closed"
    state_reason: Optional[str] = None  # "completed" | "not_planned" | None
    comments: Tuple[Comment, ...] = ()


@dataclass(frozen=True)
class PullRequest:
    number: int
    state: str  # "open" | "closed"
    draft: bool
    merged: bool
    linked_issues: Tuple[int, ...]  # somente vínculo explícito (Closes/Fixes/Refs/Issue #N no corpo)
    head_sha: Optional[str] = None
    merge_commit_sha: Optional[str] = None
    fork: bool = False  # head em outro repositório (ou desconhecido): nunca comprova execução da issue


@dataclass
class Listing:
    """Resultado de listagem; `complete` False impede qualquer liberação."""
    issues: list = field(default_factory=list)
    complete: bool = True
    problems: list = field(default_factory=list)
