"""Avaliador independente e guardas de treinamento E01 (issue #6), provisório.

Somente stdlib, CPU, sem rede. Não importa o trainer (train_kaggle.py, TRL, Transformers, Unsloth) nem reaproveita
a loss que ele reporta: a referência de loss/BPB e o scorer são reimplementados aqui. O cálculo estatístico do gate
(Clopper–Pearson, harness/eval/statistical/) pertence à #25 e não está neste pacote. Ver README.md.
"""

IGNORE_INDEX = -100
