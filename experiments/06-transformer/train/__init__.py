"""06C (#19): pre-treino pequeno do transformer da trilha 06, com orçamento, checkpoint/resume e BPB.

Módulos sem torch (rodam no CI): `schedule`, `batching`, `baselines`, `bpb`, `memory`, `budget`, `data`.
Módulos com torch: `trainer`, `evaluate`, `pretrain` (CLI), `throughput` (CLI).
Importar com `experiments/06-transformer` e a raiz do repo no sys.path.
"""
