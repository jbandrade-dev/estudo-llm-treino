"""Auxiliares de teste (CPU, stdlib): modelos causais de brinquedo e dados sintéticos do gerador."""

import math
import random


def toy_logits(ids, vocab, *, leak=False, seed=11):
    """LM de brinquedo: logits[t] = soma decrescente de embeddings de ids[0..t]. leak=True soma a sequência toda
    (atenção bidirecional), o mutante que a guarda causal deve pegar."""
    rng = random.Random(seed)
    emb = [[rng.uniform(-1, 1) for _ in range(vocab)] for _ in range(vocab)]
    out = []
    for t in range(len(ids)):
        ctx = ids if leak else ids[: t + 1]
        row = [0.0] * vocab
        for s, tok in enumerate(ctx):
            w = 1.0 / (1 + abs(t - s))
            for v in range(vocab):
                row[v] += w * emb[tok][v]
        out.append(row)
    return out


def random_batch(n_seq=3, length=7, vocab=6, seed=5, prompt_len=3):
    rng = random.Random(seed)
    batch_ids, batch_labels, batch_logits = [], [], []
    for _ in range(n_seq):
        ids = [rng.randrange(vocab) for _ in range(length)]
        labels = [-100] * prompt_len + ids[prompt_len:]
        batch_ids.append(ids)
        batch_labels.append(labels)
        batch_logits.append([[rng.gauss(0, 2) for _ in range(vocab)] for _ in range(length)])
    return batch_ids, batch_labels, batch_logits


def pre_shifted(labels):
    """Mutante BEE: labels já deslocados pelo data collator antes de o modelo deslocar de novo."""
    return labels[1:] + [-100]


def generated_cases(n=100, seed=3407, offset=900000):
    """n casos do gerador determinístico (sintéticos, fora de data/ e de qualquer holdout real)."""
    from engmath.generate import example

    rng = random.Random(seed + offset)
    return [example(offset + i, rng, False) for i in range(n)]


def perfect_predictions(cases):
    import json

    return [{"id": c["id"], "response": json.dumps(c["label"], ensure_ascii=False)} for c in cases]


def ln(x):
    return math.log(x)
