"""Texto de comentário público: sem segredo, caminho privado ou dado sensível."""

import re

_LEAD = r"(?:^|[\s(\[`\"'=:,;<>])"
_PATTERNS = [
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "token GitHub"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "token GitHub"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "token Hugging Face"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), "chave de API"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "chave de nuvem"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"), "chave de API"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "chave privada"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]{16,}"), "header Authorization"),
    (re.compile(r"(?i)\b(token|secret|password|passwd|api[_-]?key)\s*[:=]\s*\S+"), "credencial"),
    (re.compile(r"(?i)\b[a-z]:[\\/]"), "caminho Windows"),
    (re.compile(_LEAD + r"/(?:home|users|root|mnt|tmp|var|private|etc|opt|srv)/", re.I), "caminho absoluto privado"),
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


def scrub(text, limit=160):
    """Diagnóstico seguro: devolve o texto truncado ou um marcador se parecer sensível (nunca ecoa o valor)."""
    text = str(text).replace("\n", " ").replace("\r", " ")
    try:
        check_public_text("diagnóstico", text)
    except UnsafeText:
        return "[redigido: conteúdo sensível]"
    return text if len(text) <= limit else text[:limit] + "…"
