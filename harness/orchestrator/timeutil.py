"""Timestamps UTC determinísticos. Fração além de microssegundos é truncada, nunca arredondada para cima."""

import re
from datetime import datetime, timedelta, timezone

_TS = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?(Z|\+00:00)$")


class TimeError(ValueError):
    pass


def parse_utc(text):
    if not isinstance(text, str):
        raise TimeError("timestamp não é texto")
    m = _TS.match(text.strip())
    if not m:
        raise TimeError("timestamp UTC inválido: %r" % text)
    y, mo, d, h, mi, s, frac, _ = m.groups()
    micro = int((frac or "0")[:6].ljust(6, "0"))
    try:
        return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s), micro, tzinfo=timezone.utc)
    except ValueError as exc:
        raise TimeError(str(exc))


def fmt_seconds(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fmt_precise(dt):
    """Segundos inteiros quando possível; senão microssegundos completos (sem perda de precisão)."""
    dt = dt.astimezone(timezone.utc)
    if dt.microsecond == 0:
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def add_hours(dt, hours):
    return dt + timedelta(hours=hours)


def expired(now, lease_until):
    """Limite exclusivo: now >= lease_until já está expirado."""
    return now >= lease_until
