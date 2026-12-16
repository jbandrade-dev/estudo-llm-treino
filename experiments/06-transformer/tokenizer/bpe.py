"""BPE byte-level em Python puro (stdlib), sem perdas (issue #17, 06A).

Contrato combinado com #18/#19 (publicado no CLAIM da #17):

- ``vocab_size``: int; ids sempre em ``[0, vocab_size)``.
- ``pad_id = 0``, ``bos_id = 1``, ``eos_id = 2`` (ints, nunca None).
- ids 3..258 são os 256 bytes crus; ids >= 259 são merges, na ordem de criação.
- ``encode(text) -> list[int]`` não acrescenta BOS/EOS nem normaliza o texto.
- ``decode(encode(text)) == text`` para qualquer ``str`` (inclusive surrogates
  isolados, via ``surrogatepass``). Ids especiais viram string vazia no decode.

O pré-tokenizador separa letras (com espaço inicial opcional), cada dígito
isolado, pontuação/símbolos (com espaço opcional) e espaços. Caixa e símbolos
não são alterados: a normalização do corpus é responsabilidade de data/.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

FORMAT = "engmath-bytebpe/1"
PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>")
BYTE_OFFSET = len(SPECIAL_TOKENS)
FIRST_MERGE_ID = BYTE_OFFSET + 256
# Cobertura total: todo caractere é espaço (\s), dígito (\d), "_", outra
# classe de \w (letras) ou [^\s\w]; o encode verifica a contiguidade.
PRETOKEN_PATTERN = r" ?[^\W\d_]+|\d| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"
_PRETOKEN_RE = re.compile(PRETOKEN_PATTERN)
_ENC_ERRORS = "surrogatepass"
DEFAULT_ARTIFACT = Path(__file__).resolve().parent / "artifacts" / "bpe8k.json"


def pretokenize(text: str) -> list[str]:
    """Divide ``text`` em pedaços contíguos cuja concatenação é ``text``."""
    pieces = []
    pos = 0
    for m in _PRETOKEN_RE.finditer(text):
        if m.start() != pos:  # pragma: no cover - o padrão cobre todo caractere
            raise AssertionError("pré-tokenizador deixou lacuna em %d" % pos)
        pieces.append(m.group())
        pos = m.end()
    if pos != len(text):  # pragma: no cover
        raise AssertionError("pré-tokenizador não cobriu o fim do texto")
    return pieces


def _merge_word(word: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out = []
    i, n = 0, len(word)
    a, b = pair
    while i < n:
        if i + 1 < n and word[i] == a and word[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


class ByteBPETokenizer:
    """Tokenizer carregado de um artefato ``engmath-bytebpe/1``."""

    pad_id = PAD_ID
    bos_id = BOS_ID
    eos_id = EOS_ID

    def __init__(self, merges: Iterable[Iterable[int]], *, metadata: dict | None = None):
        merges = [tuple(int(x) for x in m) for m in merges]
        self.merges: list[tuple[int, int]] = merges
        self.vocab_size = FIRST_MERGE_ID + len(merges)
        self.metadata = dict(metadata or {})
        self._ranks: dict[tuple[int, int], int] = {}
        token_bytes: list[bytes] = [b""] * BYTE_OFFSET + [bytes([i]) for i in range(256)]
        for rank, (a, b) in enumerate(merges):
            new_id = FIRST_MERGE_ID + rank
            if len(merges[rank]) != 2 or not (0 <= a < new_id and 0 <= b < new_id):
                raise ValueError("merge %d inválido: %r" % (rank, merges[rank]))
            if a < BYTE_OFFSET or b < BYTE_OFFSET:
                raise ValueError("merge %d usa token especial" % rank)
            if (a, b) in self._ranks:
                raise ValueError("merge %d repetido: %r" % (rank, (a, b)))
            self._ranks[(a, b)] = rank
            token_bytes.append(token_bytes[a] + token_bytes[b])
        self._token_bytes = token_bytes
        self._cache: dict[str, tuple[int, ...]] = {}

    # -- API do contrato -------------------------------------------------
    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("encode espera str, recebeu %s" % type(text).__name__)
        ids: list[int] = []
        cache = self._cache
        for piece in pretokenize(text):
            got = cache.get(piece)
            if got is None:
                got = self._encode_piece(piece)
                if len(cache) < 200_000:
                    cache[piece] = got
            ids.extend(got)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        buf = bytearray()
        tb = self._token_bytes
        n = self.vocab_size
        for i in ids:
            if isinstance(i, bool):
                raise TypeError("id booleano não é aceito: %r" % (i,))
            if not isinstance(i, int):
                try:
                    i = int(i)  # aceita inteiros numpy/torch
                except (TypeError, ValueError):
                    raise TypeError("id não inteiro: %r" % (i,)) from None
            if not 0 <= i < n:
                raise ValueError("id fora do vocabulário: %d (vocab_size=%d)" % (i, n))
            buf += tb[i]
        try:
            return bytes(buf).decode("utf-8", _ENC_ERRORS)
        except UnicodeDecodeError:
            # Sequência gerada por modelo pode não ser UTF-8 válido.
            return bytes(buf).decode("utf-8", "replace")

    # -- utilidades ------------------------------------------------------
    def token_bytes(self, token_id: int) -> bytes:
        return self._token_bytes[token_id]

    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        word = [b + BYTE_OFFSET for b in piece.encode("utf-8", _ENC_ERRORS)]
        ranks = self._ranks
        while len(word) > 1:
            best = None
            best_rank = None
            for pair in zip(word, word[1:]):
                r = ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = pair, r
            if best is None:
                break
            word = _merge_word(word, best, FIRST_MERGE_ID + best_rank)
        return tuple(word)

    def to_dict(self) -> dict:
        return {
            "format": FORMAT,
            "vocab_size": self.vocab_size,
            "special_tokens": {"pad": [PAD_ID, SPECIAL_TOKENS[0]], "bos": [BOS_ID, SPECIAL_TOKENS[1]], "eos": [EOS_ID, SPECIAL_TOKENS[2]]},
            "byte_offset": BYTE_OFFSET,
            "pretokenizer": PRETOKEN_PATTERN,
            "merges": [list(m) for m in self.merges],
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> str:
        """Grava JSON canônico (UTF-8, LF, chaves ordenadas) e devolve o SHA-256."""
        data = (json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        Path(path).write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def from_dict(cls, doc: dict) -> "ByteBPETokenizer":
        if doc.get("format") != FORMAT:
            raise ValueError("formato de tokenizer desconhecido: %r" % doc.get("format"))
        if doc.get("pretokenizer") != PRETOKEN_PATTERN:
            raise ValueError("pré-tokenizador do artefato difere do código")
        if doc.get("byte_offset") != BYTE_OFFSET:
            raise ValueError("byte_offset do artefato difere do código")
        tok = cls(doc["merges"], metadata=doc.get("metadata"))
        if tok.vocab_size != doc.get("vocab_size"):
            raise ValueError("vocab_size declarado %r difere do calculado %d" % (doc.get("vocab_size"), tok.vocab_size))
        return tok


def load_tokenizer(path: str | Path | None = None) -> ByteBPETokenizer:
    """Carrega o artefato (padrão: ``artifacts/bpe8k.json`` commitado)."""
    p = Path(path) if path is not None else DEFAULT_ARTIFACT
    return ByteBPETokenizer.from_dict(json.loads(p.read_text(encoding="utf-8")))


def train_bpe(texts: Iterable[str], vocab_size: int, *, min_frequency: int = 2) -> ByteBPETokenizer:
    """Treina merges BPE byte-level de forma determinística.

    Desempate: maior contagem; em empate, menor par (a, b). Para quando o
    vocabulário atinge ``vocab_size`` ou nenhum par tem contagem >= min_frequency.
    """
    if vocab_size < FIRST_MERGE_ID:
        raise ValueError("vocab_size mínimo é %d" % FIRST_MERGE_ID)
    counts: Counter[str] = Counter()
    for t in texts:
        counts.update(pretokenize(t))
    words: list[list[int]] = []
    freqs: list[int] = []
    for piece, f in sorted(counts.items()):
        w = [b + BYTE_OFFSET for b in piece.encode("utf-8", _ENC_ERRORS)]
        if len(w) > 1:
            words.append(w)
            freqs.append(f)
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    where: dict[tuple[int, int], set[int]] = defaultdict(set)
    for wi, w in enumerate(words):
        f = freqs[wi]
        for p in zip(w, w[1:]):
            pair_counts[p] += f
            where[p].add(wi)
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)
    merges: list[tuple[int, int]] = []
    n_merges = vocab_size - FIRST_MERGE_ID
    while len(merges) < n_merges and heap:
        negc, pair = heapq.heappop(heap)
        cur = pair_counts.get(pair, 0)
        if cur != -negc:
            if cur > 0:
                heapq.heappush(heap, (-cur, pair))
            continue
        if cur < min_frequency:
            break
        new_id = FIRST_MERGE_ID + len(merges)
        merges.append(pair)
        touched = set()
        for wi in sorted(where.pop(pair, ())):
            w = words[wi]
            f = freqs[wi]
            for p in zip(w, w[1:]):
                pair_counts[p] -= f
                touched.add(p)
            nw = _merge_word(w, pair, new_id)
            words[wi] = nw
            for p in zip(nw, nw[1:]):
                pair_counts[p] += f
                where[p].add(wi)
                touched.add(p)
        for p in touched:
            c = pair_counts.get(p, 0)
            if c <= 0:
                pair_counts.pop(p, None)
                where.pop(p, None)
            else:
                heapq.heappush(heap, (-c, p))
    return ByteBPETokenizer(merges)
