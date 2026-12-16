"""Ponto de entrada estável do tokenizer da trilha 06 (issue #17).

Funciona como ``tokenizer.tokenizer_api`` (pacote) ou como módulo solto com só
a pasta ``tokenizer/`` no ``sys.path``.
"""

try:
    from .bpe import BOS_ID, EOS_ID, PAD_ID, ByteBPETokenizer, load_tokenizer  # noqa: F401
except ImportError:  # importado como módulo solto
    from bpe import BOS_ID, EOS_ID, PAD_ID, ByteBPETokenizer, load_tokenizer  # noqa: F401

__all__ = ["BOS_ID", "EOS_ID", "PAD_ID", "ByteBPETokenizer", "load_tokenizer"]
