"""Adapters de leitura. Nenhum adapter expõe escrita (sem post_comment no MVP)."""

import json
import re
import subprocess
from typing import Optional

from .model import Comment, Issue, Listing, PullRequest


class AdapterError(RuntimeError):
    """Falha ou incompletude de leitura. Sempre fecha o gate (nenhuma liberação)."""


def issue_from_dict(d):
    comments = tuple(Comment(id=int(c["id"]), user=c["user"], created_at=c["created_at"],
                             updated_at=c.get("updated_at", c["created_at"]), body=c.get("body") or "")
                     for c in d.get("comments", ()))
    return Issue(number=int(d["number"]), title=d.get("title", ""), body=d.get("body") or "", state=d["state"],
                 state_reason=d.get("state_reason"), comments=comments)


def pr_from_dict(d):
    return PullRequest(number=int(d["number"]), state=d["state"], draft=bool(d.get("draft", False)),
                       merged=bool(d.get("merged", False)),
                       linked_issues=tuple(int(x) for x in d.get("linked_issues", ())),
                       head_sha=d.get("head_sha"), merge_commit_sha=d.get("merge_commit_sha"))


class FakeAdapter:
    """Cenário em memória (JSON). `on_read(adapter, n_reads)` permite injetar comentário entre leituras."""

    def __init__(self, scenario, on_read=None):
        self._issues = {int(i["number"]): dict(i) for i in scenario.get("issues", ())}
        self._prs = [pr_from_dict(p) for p in scenario.get("prs", ())]
        self.incomplete = bool(scenario.get("incomplete", False))
        self.fail_issue = set(int(x) for x in scenario.get("fail_issue", ()))
        self.reads = 0
        self.on_read = on_read

    def _tick(self):
        self.reads += 1
        if self.on_read:
            self.on_read(self, self.reads)

    def add_comment(self, number, comment):
        self._issues[number].setdefault("comments", []).append(comment)

    def list_open_issues(self):
        self._tick()
        out = [issue_from_dict(i) for n, i in sorted(self._issues.items()) if i["state"] == "open"]
        if self.incomplete:
            return Listing(issues=out, complete=False, problems=["paginação incompleta"])
        return Listing(issues=out)

    def get_issue(self, number) -> Optional[Issue]:
        self._tick()
        if number in self.fail_issue:
            raise AdapterError("falha ao ler #%d" % number)
        d = self._issues.get(number)
        return issue_from_dict(d) if d else None

    def list_prs(self):
        self._tick()
        if self.incomplete:
            return Listing(issues=list(self._prs), complete=False, problems=["paginação incompleta"])
        return Listing(issues=list(self._prs))


_REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_LINK = re.compile(r"(?im)^\s*(?:closes|fixes|resolves|refs|issue)\s*:?\s*#(\d+)\b")


def default_runner(argv, timeout):
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, shell=False, check=False)
    return proc.returncode, proc.stdout, proc.stderr


class GhRestAdapter:
    """`gh api` REST por subprocesso (somente GET), argumentos fixos, timeout, paginação manual, falha fechada."""

    def __init__(self, repo, runner=default_runner, timeout=30, per_page=100, max_pages=50):
        if not _REPO.match(repo or ""):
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
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise AdapterError("gh api falhou (%s)" % type(exc).__name__)
        if code != 0:
            raise AdapterError("gh api retornou código %s para %s" % (code, path))
        try:
            return json.loads(out)
        except ValueError:
            raise AdapterError("resposta não é JSON para %s" % path)

    def _paginate(self, path, params=None):
        items = []
        for page in range(1, self.max_pages + 1):
            p = dict(params or {})
            p.update({"per_page": str(self.per_page), "page": str(page)})
            chunk = self._get(path, p)
            if not isinstance(chunk, list) or any(not isinstance(x, dict) for x in chunk):
                raise AdapterError("página inesperada em %s" % path)
            if len(chunk) > self.per_page:
                raise AdapterError("página maior que per_page em %s" % path)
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
            for key in ("id", "created_at"):
                if key not in c:
                    raise KeyError(key)
            user = c.get("user")
            return Comment(id=int(c["id"]), user=(user.get("login", "") if isinstance(user, dict) else ""),
                           created_at=str(c["created_at"]), updated_at=str(c.get("updated_at", c["created_at"])),
                           body=c.get("body") or "")
        return tuple(self._checked("comentário de #%d" % number, lambda c=c: one(c))
                     for c in self._paginate("issues/%d/comments" % number))

    def _issue(self, d):
        def head():
            if d["state"] not in ("open", "closed"):
                raise ValueError("state")
            return int(d["number"])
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
            return PullRequest(number=int(d["number"]), state=d["state"], draft=bool(d.get("draft")),
                               merged=bool(d.get("merged_at")),
                               linked_issues=tuple(sorted({int(n) for n in _LINK.findall(d.get("body") or "")})),
                               head_sha=(d.get("head") or {}).get("sha"),
                               merge_commit_sha=d.get("merge_commit_sha"))
        try:
            return Listing(issues=[self._checked("PR", lambda d=d: one(d)) for d in self._paginate("pulls", {"state": "all"})])
        except AdapterError as exc:
            return Listing(complete=False, problems=[str(exc)])
