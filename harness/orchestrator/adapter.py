"""Adapters de leitura. Nenhum adapter expõe escrita (sem post_comment no MVP)."""

import copy
import json
import re
import subprocess
from typing import Optional

from .model import Comment, Issue, Listing, PullRequest


class AdapterError(RuntimeError):
    """Falha ou incompletude de leitura. Sempre fecha o gate (nenhuma liberação)."""


def _int(v, what):
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise AdapterError("%s inválido (inteiro positivo esperado)" % what)
    return v


def _text(v, what, allow_empty=False):
    if not isinstance(v, str) or (not allow_empty and not v.strip()):
        raise AdapterError("%s inválido (texto não vazio esperado)" % what)
    return v


def _opt_sha(v, what):
    if v is None:
        return None
    if not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{40}", v):
        raise AdapterError("%s inválido (40 hex minúsculos)" % what)
    return v


def comment_from_dict(c):
    if not isinstance(c, dict):
        raise AdapterError("comentário inválido")
    created = _text(c.get("created_at"), "created_at")
    updated = c.get("updated_at", created)
    body = c.get("body")
    if body is not None and not isinstance(body, str):
        raise AdapterError("body de comentário inválido")
    return Comment(id=_int(c.get("id"), "id de comentário"), user=_text(c.get("user"), "autor"),
                   created_at=created, updated_at=_text(updated, "updated_at"), body=body or "")


def issue_from_dict(d):
    if not isinstance(d, dict):
        raise AdapterError("issue inválida")
    if d.get("state") not in ("open", "closed"):
        raise AdapterError("state de issue inválido")
    reason = d.get("state_reason")
    if reason is not None and not isinstance(reason, str):
        raise AdapterError("state_reason inválido")
    body = d.get("body")
    if body is not None and not isinstance(body, str):
        raise AdapterError("body de issue inválido")
    comments = d.get("comments", ())
    if not isinstance(comments, (list, tuple)):
        raise AdapterError("comments inválido")
    return Issue(number=_int(d.get("number"), "número de issue"), title=str(d.get("title", "")), body=body or "",
                 state=d["state"], state_reason=reason, comments=tuple(comment_from_dict(c) for c in comments))


def pr_from_dict(d):
    if not isinstance(d, dict):
        raise AdapterError("PR inválido")
    if d.get("state") not in ("open", "closed"):
        raise AdapterError("state de PR inválido")
    linked = d.get("linked_issues", ())
    if not isinstance(linked, (list, tuple)):
        raise AdapterError("linked_issues inválido")
    return PullRequest(number=_int(d.get("number"), "número de PR"), state=d["state"],
                       draft=bool(d.get("draft", False)), merged=bool(d.get("merged", False)),
                       linked_issues=tuple(_int(x, "issue vinculada") for x in linked),
                       head_sha=_opt_sha(d.get("head_sha"), "head_sha"),
                       merge_commit_sha=_opt_sha(d.get("merge_commit_sha"), "merge_commit_sha"),
                       fork=bool(d.get("fork", False)))


class FakeAdapter:
    """Cenário em memória (JSON). `on_read(adapter, n_reads)` permite injetar comentário entre leituras."""

    def __init__(self, scenario, on_read=None):
        if not isinstance(scenario, dict):
            raise AdapterError("cenário inválido")
        for key in ("issues", "prs", "fail_issue"):
            if not isinstance(scenario.get(key, ()), (list, tuple)):
                raise AdapterError("cenário inválido: %s deve ser lista" % key)
        self._issues = {}
        for i in scenario.get("issues", ()):
            n = issue_from_dict(i).number  # validação antecipada: cenário malformado nunca vira KeyError solto
            if n in self._issues:
                raise AdapterError("issue #%d duplicada no cenário" % n)
            self._issues[n] = copy.deepcopy(i)
        self._prs = [pr_from_dict(p) for p in scenario.get("prs", ())]
        self.incomplete = bool(scenario.get("incomplete", False))
        self.fail_issue = set(_int(x, "fail_issue") for x in scenario.get("fail_issue", ()))
        self.reads = 0
        self.calls = {}
        self.on_read = on_read

    def _tick(self, name):
        self.reads += 1
        self.calls[name] = self.calls.get(name, 0) + 1
        if self.on_read:
            self.on_read(self, self.reads)

    def add_comment(self, number, comment):
        self._issues[number].setdefault("comments", []).append(comment)

    def list_open_issues(self):
        self._tick("list_open_issues")
        out = [issue_from_dict(i) for n, i in sorted(self._issues.items()) if i["state"] == "open"]
        if self.incomplete:
            return Listing(issues=out, complete=False, problems=["paginação incompleta"])
        return Listing(issues=out)

    def get_issue(self, number) -> Optional[Issue]:
        self._tick("get_issue")
        if number in self.fail_issue:
            raise AdapterError("falha ao ler #%d" % number)
        d = self._issues.get(number)
        return issue_from_dict(d) if d else None

    def list_prs(self):
        self._tick("list_prs")
        if self.incomplete:
            return Listing(issues=list(self._prs), complete=False, problems=["paginação incompleta"])
        return Listing(issues=list(self._prs))


_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9_.-]+$")
_LINE = re.compile(r"(?im)^[ \t]*(?:[-*+][ \t]+)?(?:closes|fixes|resolves|refs|issue)[ \t]*:?[ \t]*"
                   r"(#\d+(?:[ \t]*(?:,|;|and|e)?[ \t]*#\d+)*)\b")


def linked_issues(body):
    """Vínculo explícito: linhas `Closes|Fixes|Resolves|Refs|Issue #N[, #M]` (com ou sem marcador de lista)."""
    out = set()
    for m in _LINE.finditer(body or ""):
        out.update(int(n) for n in re.findall(r"#(\d+)", m.group(1)))
    return tuple(sorted(out))


def default_runner(argv, timeout):
    proc = subprocess.run(argv, capture_output=True, encoding="utf-8", errors="strict", timeout=timeout,
                          shell=False, check=False)
    return proc.returncode, proc.stdout, proc.stderr


class GhRestAdapter:
    """`gh api` REST por subprocesso (somente GET), argumentos fixos, timeout, paginação manual, falha fechada."""

    def __init__(self, repo, runner=default_runner, timeout=30, per_page=100, max_pages=50):
        if not isinstance(repo, str) or not _REPO.match(repo) or any(seg in (".", "..") for seg in repo.split("/")):
            raise ValueError("repo inválido")
        # A API do GitHub limita per_page a 100: valor maior faria o servidor devolver páginas curtas
        # e a paginação pararia cedo demais (listagem silenciosamente incompleta).
        if not (isinstance(per_page, int) and not isinstance(per_page, bool) and 1 <= per_page <= 100):
            raise ValueError("per_page deve estar entre 1 e 100")
        if not (isinstance(max_pages, int) and not isinstance(max_pages, bool) and max_pages >= 1):
            raise ValueError("max_pages inválido")
        self.repo, self.runner, self.timeout = repo, runner, timeout
        self.per_page, self.max_pages = per_page, max_pages

    def _get(self, path, params=None):
        argv = ["gh", "api", "-X", "GET", "repos/%s/%s" % (self.repo, path)]
        for k, v in sorted((params or {}).items()):
            argv += ["-f", "%s=%s" % (k, v)]
        try:
            code, out, _err = self.runner(argv, self.timeout)
        except (subprocess.TimeoutExpired, OSError, ValueError) as exc:  # ValueError inclui UnicodeDecodeError
            raise AdapterError("gh api falhou (%s)" % type(exc).__name__)
        if code != 0:
            raise AdapterError("gh api retornou código %s para %s" % (code, path))
        try:
            return json.loads(out)
        except ValueError:
            raise AdapterError("resposta não é JSON para %s" % path)

    def _paginate(self, path, params=None):
        items, seen = [], set()
        ident = "id" if path.endswith("/comments") else "number"
        for page in range(1, self.max_pages + 1):
            p = dict(params or {})
            p.update({"per_page": str(self.per_page), "page": str(page)})
            chunk = self._get(path, p)
            if not isinstance(chunk, list) or any(not isinstance(x, dict) for x in chunk):
                raise AdapterError("página inesperada em %s" % path)
            if len(chunk) > self.per_page:
                raise AdapterError("página maior que per_page em %s" % path)
            for x in chunk:
                key = x.get(ident)
                if key is not None:
                    if key in seen:
                        raise AdapterError("identidade duplicada entre páginas em %s: listagem inconsistente" % path)
                    seen.add(key)
            items.extend(chunk)
            if len(chunk) < self.per_page:
                return items
        raise AdapterError("limite de páginas atingido em %s: listagem incompleta" % path)

    @staticmethod
    def _checked(what, build):
        """Payload malformado vira AdapterError (listagem incompleta), nunca KeyError/TypeError solto."""
        try:
            return build()
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise AdapterError("payload inválido em %s (%s)" % (what, type(exc).__name__))

    def _comments(self, number):
        def one(c):
            if not isinstance(c, dict):
                raise AdapterError("comentário inválido")
            for key in ("id", "created_at", "updated_at", "body"):
                if key not in c:
                    raise KeyError(key)  # campo ausente = payload incompleto (um CLAIM poderia sumir)
            if not isinstance(c["body"], str):
                raise ValueError("body")
            user = c.get("user")
            login = user.get("login") if isinstance(user, dict) else None
            return comment_from_dict({"id": c["id"], "user": login, "created_at": c["created_at"],
                                      "updated_at": c["updated_at"], "body": c["body"]})
        return tuple(self._checked("comentário de #%d" % number, lambda c=c: one(c))
                     for c in self._paginate("issues/%d/comments" % number))

    def _issue(self, d):
        def head():
            if d["state"] not in ("open", "closed"):
                raise ValueError("state")
            reason = d.get("state_reason")
            if reason is not None and not isinstance(reason, str):
                raise ValueError("state_reason")
            body = d.get("body")
            if body is not None and not isinstance(body, str):
                raise ValueError("body")
            return _int(d["number"], "número de issue")
        n = self._checked("issue", head)
        return Issue(number=n, title=str(d.get("title", "")), body=d.get("body") or "", state=d["state"],
                     state_reason=d.get("state_reason"), comments=self._comments(n))

    def list_open_issues(self):
        try:
            raw = self._paginate("issues", {"state": "open"})
            return Listing(issues=[self._issue(d) for d in raw if "pull_request" not in d])
        except AdapterError as exc:
            return Listing(complete=False, problems=[str(exc)])

    def get_issue(self, number):
        d = self._get("issues/%d" % number)
        if not isinstance(d, dict) or "number" not in d:
            raise AdapterError("resposta inesperada para #%d" % number)
        if "pull_request" in d:
            return None  # um PR não é issue de dependência
        return self._issue(d)

    def list_prs(self):
        def one(d):
            if d["state"] not in ("open", "closed"):
                raise ValueError("state")
            body = d.get("body")
            if body is not None and not isinstance(body, str):
                raise ValueError("body")
            head = d.get("head")
            if not isinstance(head, dict):
                raise ValueError("head")
            hrepo = head.get("repo") if isinstance(head.get("repo"), dict) else {}
            full = hrepo.get("full_name")
            fork = not (isinstance(full, str) and full.lower() == self.repo.lower())  # desconhecido = fork
            return PullRequest(number=_int(d["number"], "número de PR"), state=d["state"], draft=bool(d.get("draft")),
                               merged=bool(d.get("merged_at")), linked_issues=linked_issues(body),
                               head_sha=_opt_sha(head.get("sha"), "head.sha"),
                               merge_commit_sha=_opt_sha(d.get("merge_commit_sha"), "merge_commit_sha"), fork=fork)
        try:
            return Listing(issues=[self._checked("PR", lambda d=d: one(d)) for d in self._paginate("pulls", {"state": "all"})])
        except AdapterError as exc:
            return Listing(complete=False, problems=[str(exc)])
