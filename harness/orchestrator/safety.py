"""Texto de comentário público: sem segredo, caminho privado ou dado sensível."""

import re

_PATTERNS = [
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "token GitHub"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "token GitHub"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}"), "header Authorization"),
    (re.compile(r"(?i)\b(token|secret|password|passwd|api[_-]?key)\s*[:=]\s*\S+"), "credencial"),
    (re.compile(r"(?i)\b[a-z]:[\\/]"), "caminho Windows"),
    (re.compile(r"(?:^|[\s(])/(?:home|users|root|mnt|tmp|var)/", re.I), "caminho absoluto privado"),
    (re.compile(r"\\\\[^\s\\]+\\"), "caminho UNC"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "e-mail"),
]


class UnsafeText(ValueError):
    pass


def check_public_text(label, value):
    """Levanta UnsafeText se `value` parecer conter segredo ou caminho privado. Nunca ecoa o valor."""
    for pattern, kind in _PATTERNS:
        if pattern.search(value or ""):
            raise UnsafeText("campo %s parece conter %s; recusado" % (label, kind))
    return value
