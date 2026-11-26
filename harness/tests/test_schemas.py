"""Testes dos schemas H01 (stdlib unittest; também rodam com pytest). CPU, sem rede."""

import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from decimal import Decimal
from pathlib import Path

try:  # opcional: só para paridade diferencial com o draft 2020-12
    import jsonschema
except ImportError:  # pragma: no cover
    jsonschema = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harness.schemas import minischema, validate as v  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SCHEMAS = ROOT / "harness" / "schemas"

VALID_EXPECTED = {
    "run_manifest_completed.json": v.STATUS_OK,
    "run_manifest_planned.json": v.STATUS_PENDENTE,
    "run_manifest_failed.json": v.STATUS_OK,
    "experiment_spec.json": v.STATUS_OK,
    "review_pass.json": v.STATUS_OK,
}
INVALID_EXPECTED = {
    "run_manifest_missing_hash.json": "E_MISSING_HASH",
    "run_manifest_missing_dataset.json": "E_MISSING_DATASET",
    "run_manifest_missing_authorization.json": "E_MISSING_AUTHORIZATION",
    "run_manifest_missing_metric.json": "E_MISSING_METRIC",
    "not_json.json": "E_INVALID_JSON",
}


def load(group, name):
    return v.load_json_strict(FIXTURES / group / name)


def _del(*keys):
    def fn(doc):
        node = doc
        for k in keys[:-1]:
            node = node[k]
        del node[keys[-1]]
    return fn


def _set(*keys_and_value):
    *keys, value = keys_and_value

    def fn(doc):
        node = doc
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = value
    return fn


def _multi(*fns):
    def fn(doc):
        for f in fns:
            f(doc)
    return fn


M = "run_manifest_completed.json"
F = "run_manifest_failed.json"
S = "experiment_spec.json"
R = "review_pass.json"
TRAIN_PATH = "harness/tests/fixtures/artifacts/train.jsonl"


def _holdout_path(path):
    return _set("dataset", "files", 1, "path", path)


# Caminhos fora da política repo-relative portátil (todos E_INVALID_PATH), aplicados ao holdout da fixture.
PATH_REJECTIONS = [
    ("ponto final (alias Windows)", TRAIN_PATH + "."),
    ("espaço final (alias Windows)", TRAIN_PATH + " "),
    ("ponto e espaço finais", TRAIN_PATH + ". ."),
    ("segmento intermediário com ponto final", "harness./tests/fixtures/artifacts/train.jsonl"),
    ("absoluto POSIX", "/" + TRAIN_PATH),
    ("absoluto Windows", "D:/" + TRAIN_PATH),
    ("relativo a drive", "D:" + TRAIN_PATH),
    ("UNC", "//server/share/train.jsonl"),
    ("prefixo de dispositivo Windows", "\\\\?\\D:\\train.jsonl"),
    ("barra invertida", TRAIN_PATH.replace("/", "\\")),
    ("alias '.\\' com barra invertida e caixa", ".\\" + TRAIN_PATH.upper().replace("/", "\\")),
    ("segmento '.'", "./" + TRAIN_PATH),
    ("segmento '..'", "harness/../" + TRAIN_PATH),
    ("só '..'", ".."),
    ("segmento vazio", TRAIN_PATH.replace("/", "//", 1)),
    ("barra final", "harness/tests/"),
    ("NUL", TRAIN_PATH + "\u0000"),
    ("ZWSP", TRAIN_PATH.replace("train", "tr\u200bain")),
    ("NBSP", TRAIN_PATH.replace("train", "train\u00a0")),
    ("RLO", TRAIN_PATH.replace("train", "\u202etrain")),
    ("fluxo alternativo NTFS", TRAIN_PATH + ":stream"),
    ("caractere reservado Windows", "harness/a<b>.jsonl"),
    ("dispositivo NUL", "harness/nul"),
    ("dispositivo com extensão", "harness/AUX.txt"),
    ("dispositivo COM1", "harness/com1.jsonl"),
    ("dispositivo LPT sobrescrito", "harness/LPT\u00b9"),
    ("dispositivo CONOUT$", "harness/CONOUT$"),
    ("dispositivo com espaço antes da extensão", "harness/nul .txt"),
    ("nome curto 8.3", "harness/tests/fixtures/artifacts/TRAIN~1.JSO"),
    ("só espaço", " "),
]

# (nome, fixture-base, mutação, código esperado)
MUTATIONS = [
    # hash
    ("manifest sem commit", M, _del("commit"), "E_MISSING_HASH"),
    ("manifest sem config.sha256", M, _del("config", "sha256"), "E_MISSING_HASH"),
    ("manifest sem config", M, _del("config"), "E_MISSING_HASH"),
    ("manifest sem dataset.manifest_sha256", M, _del("dataset", "manifest_sha256"), "E_MISSING_HASH"),
    ("arquivo de dataset sem sha256", M, _del("dataset", "files", 0, "sha256"), "E_MISSING_HASH"),
    ("metrics sem sha256", M, _del("metrics", "sha256"), "E_MISSING_HASH"),
    ("artefato sem sha256", M, _del("artifacts", 0, "sha256"), "E_MISSING_HASH"),
    ("sha256 curto", M, _set("config", "sha256", "abc"), "E_INVALID_HASH"),
    ("sha256 maiúsculo", M, _set("config", "sha256", "A" * 64), "E_INVALID_HASH"),
    ("sha256 com quebra de linha final", M, _set("config", "sha256", "a1" * 32 + "\n"), "E_INVALID_HASH"),
    ("commit curto", M, _set("commit", "ca6c960"), "E_INVALID_HASH"),
    # dataset
    ("manifest sem dataset", M, _del("dataset"), "E_MISSING_DATASET"),
    ("dataset sem arquivos", M, _set("dataset", "files", []), "E_MISSING_DATASET"),
    ("dataset sem revision", M, _del("dataset", "revision"), "E_MISSING_DATASET"),
    ("holdout usado em treino", M, _set("dataset", "holdout_used_for_training", True), "E_HOLDOUT_TRAINING"),
    ("sem declaração de holdout", M, _del("dataset", "holdout_used_for_training"), "E_MISSING_DATASET"),
    # autorização
    ("manifest sem authorization", M, _del("authorization"), "E_MISSING_AUTHORIZATION"),
    ("authorization sem source", M, _del("authorization", "source"), "E_MISSING_AUTHORIZATION"),
    ("authorization.source vazio", M, _set("authorization", "source", ""), "E_MISSING_AUTHORIZATION"),
    ("authorization sem max_cost", M, _del("authorization", "max_cost"), "E_MISSING_AUTHORIZATION"),
    ("CUDA sem autorização de GPU", M, _set("hardware", "device", "cuda"), "E_GPU_NOT_AUTHORIZED"),
    ("consumo acima do limite", M, _set("observed", "steps", 31), "E_BUDGET_EXCEEDED"),
    ("custo observado acima do limite", M, _set("observed", "cost", 0.01), "E_BUDGET_EXCEEDED"),
    ("limite negativo", M, _set("authorization", "max_cost", -1), "E_RANGE"),
    # métricas
    ("manifest sem metrics_planned", M, _del("metrics_planned"), "E_MISSING_METRIC"),
    ("metrics_planned vazio", M, _set("metrics_planned", []), "E_MISSING_METRIC"),
    ("COMPLETED sem metrics", M, _del("metrics"), "E_MISSING_METRIC"),
    ("metrics.names vazio", M, _set("metrics", "names", []), "E_MISSING_METRIC"),
    ("métrica planejada não reportada", M, _set("metrics", "names", ["metric_a"]), "E_MISSING_METRIC"),
    ("metrics_planned repetido", M, _set("metrics_planned", ["metric_a", "metric_a"]), "E_SIZE"),
    # estados e vocabulários separados
    ("run_state de issue (DONE)", M, _set("run_state", "DONE"), "E_VALUE_NOT_ALLOWED"),
    ("run_state com veredito (PASS)", M, _set("run_state", "PASS"), "E_VALUE_NOT_ALLOWED"),
    ("run_state com status de validação (PENDENTE)", M, _set("run_state", "PENDENTE"), "E_VALUE_NOT_ALLOWED"),
    ("phase C3 (legado) no lugar de P", M, _set("phase", "C3"), "E_VALUE_NOT_ALLOWED"),
    ("phase P7", M, _set("phase", "P7"), "E_VALUE_NOT_ALLOWED"),
    ("C0-C6 fora do experimento 01", M, _set("legacy_checkpoint", "C3"), "E_VALUE_NOT_ALLOWED"),
    ("COMPLETED sem observed", M, _del("observed"), "E_MISSING_FIELD"),
    ("COMPLETED sem artifacts", M, _del("artifacts"), "E_MISSING_FIELD"),
    ("FAILED sem reason", F, _del("reason"), "E_MISSING_FIELD"),
    # estrutura
    ("campo não previsto", M, _set("approved", True), "E_UNKNOWN_FIELD"),
    ("issue como texto", M, _set("issue", "3"), "E_TYPE"),
    ("seed booleano", M, _set("seed", True), "E_TYPE"),
    ("issue zero", M, _set("issue", 0), "E_RANGE"),
    ("versão futura", M, _set("schema_version", "run_manifest/2"), "E_UNSUPPORTED_SCHEMA_VERSION"),
    ("tipo trocado", M, _set("schema_version", "review/1"), "E_KIND_MISMATCH"),
    # ExperimentSpec
    ("spec sem config_hash", S, _del("config_hash"), "E_MISSING_HASH"),
    ("spec com phase C3", S, _set("phase", "C3"), "E_VALUE_NOT_ALLOWED"),
    ("spec C1 fora do 01", S, _set("legacy_checkpoint", "C1"), "E_VALUE_NOT_ALLOWED"),
    ("spec sem gates", S, _set("gates", []), "E_SIZE"),
    ("spec sem budget", S, _del("budget"), "E_MISSING_FIELD"),
    ("spec com experimento inexistente", S, _set("experiment", "07-novo"), "E_VALUE_NOT_ALLOWED"),
    ("spec com comparador inválido", S, _set("gates", 0, "comparator", "~="), "E_VALUE_NOT_ALLOWED"),
    # Review
    ("revisor igual ao executor", R, _set("reviewer", "identity", "  Fixture-EXECUTOR "), "E_REVIEWER_NOT_INDEPENDENT"),
    ("GO sem PASS", R, _multi(_set("promotion", "GO"), _set("verdict", "NEEDS_CHANGES")), "E_VALUE_NOT_ALLOWED"),
    ("verdict fora do vocabulário (FAIL)", R, _set("verdict", "FAIL"), "E_VALUE_NOT_ALLOWED"),
    ("verdict com status de validação (OK)", R, _set("verdict", "OK"), "E_VALUE_NOT_ALLOWED"),
    ("review sem evidência", R, _set("evidence", []), "E_SIZE"),
    ("evidência sem hash", R, _del("evidence", 0, "sha256"), "E_MISSING_HASH"),
    ("review sem limitations", R, _del("limitations"), "E_MISSING_FIELD"),
    ("review sem reviewed_commit", R, _del("reviewed_commit"), "E_MISSING_HASH"),
    # texto semanticamente vazio (só espaço, Unicode ou invisível) não é autorização, revisão nem métrica
    ("authorization.source só espaço", M, _set("authorization", "source", " "), "E_MISSING_AUTHORIZATION"),
    ("authorization.source só NBSP/em space", M, _set("authorization", "source", "  "), "E_MISSING_AUTHORIZATION"),
    ("authorization.source só ideográfico/quebras", M, _set("authorization", "source", "　\n\t\r"), "E_MISSING_AUTHORIZATION"),
    ("authorization.source só ZWSP/BOM", M, _set("authorization", "source", "​﻿⁠"), "E_MISSING_AUTHORIZATION"),
    ("reviewer.identity só espaço", R, _set("reviewer", "identity", "   "), "E_SIZE"),
    ("reviewer.identity só NBSP", R, _set("reviewer", "identity", " "), "E_SIZE"),
    ("executor.identity só ideográfico", R, _set("executor", "identity", "　"), "E_SIZE"),
    ("review.limitations item em branco", R, _set("limitations", [" "]), "E_SIZE"),
    ("metrics_planned só espaço", M, _set("metrics_planned", [" "]), "E_MISSING_METRIC"),
    ("metrics.names só NBSP", M, _set("metrics", "names", [" "]), "E_MISSING_METRIC"),
    ("dataset.revision só espaço", M, _set("dataset", "revision", "  "), "E_MISSING_DATASET"),
    ("spec.hypothesis só espaço", S, _set("hypothesis", "\t"), "E_SIZE"),
    ("revisor igual ao executor (NFKC, largura total)", R,
     _set("reviewer", "identity", "ｆixture-ｅxecutor"), "E_REVIEWER_NOT_INDEPENDENT"),
    ("revisor igual ao executor (NBSP interno)", R,
     _multi(_set("executor", "identity", "fixture executor"), _set("reviewer", "identity", "FIXTURE executor")),
     "E_REVIEWER_NOT_INDEPENDENT"),
    # contadores inteiros; seconds/cost podem ser fracionários
    ("observed.steps fracionário", M, _set("observed", "steps", 0.5), "E_TYPE"),
    ("observed.tokens fracionário", M, _set("observed", "tokens", 1.5), "E_TYPE"),
    ("observed.retries fracionário", M, _set("observed", "retries", 0.5), "E_TYPE"),
    ("authorization.max_steps fracionário", M, _set("authorization", "max_steps", 30.5), "E_TYPE"),
    ("authorization.max_tokens fracionário", M, _set("authorization", "max_tokens", 0.5), "E_TYPE"),
    ("authorization.max_retries fracionário", M, _set("authorization", "max_retries", 1.5), "E_TYPE"),
    ("spec budget.max_steps fracionário", S, _set("budget", "max_steps", 2.5), "E_TYPE"),
    ("spec budget.max_retries fracionário", S, _set("budget", "max_retries", 0.5), "E_TYPE"),
    ("max_steps booleano", M, _set("authorization", "max_steps", True), "E_TYPE"),
    ("seconds observado acima do limite fracionário", M, _set("observed", "seconds", 900.5), "E_BUDGET_EXCEEDED"),
    # valores não finitos em documento já carregado (API procedural), inclusive extensões
    ("não finito: max_steps +inf", M, _set("authorization", "max_steps", float("inf")), "E_NON_FINITE"),
    ("não finito: max_cost -inf", M, _set("authorization", "max_cost", float("-inf")), "E_NON_FINITE"),
    ("não finito: max_seconds NaN", M, _set("authorization", "max_seconds", float("nan")), "E_NON_FINITE"),
    ("não finito: observed.seconds inf", M, _set("observed", "seconds", float("inf")), "E_NON_FINITE"),
    ("não finito: gate threshold +inf", S, _set("gates", 0, "threshold", float("inf")), "E_NON_FINITE"),
    ("não finito: gate threshold NaN", S, _set("gates", 0, "threshold", float("nan")), "E_NON_FINITE"),
    ("não finito: extensão x- aninhada", M, _set("x-note", {"a": [1, float("inf")]}), "E_NON_FINITE"),
    ("não finito: extensão x- em spec", S, _set("x-note", float("nan")), "E_NON_FINITE"),
    # colisão conhecida de hash/caminho entre treino e holdout (não prova ausência de vazamento)
    ("holdout com mesmo sha256 do treino", M,
     _set("dataset", "files", 1, "sha256", load("valid", M)["dataset"]["files"][0]["sha256"]), "E_HOLDOUT_TRAINING"),
    ("holdout com mesmo caminho do treino", M,
     _set("dataset", "files", 1, "path", load("valid", M)["dataset"]["files"][0]["path"]), "E_HOLDOUT_TRAINING"),
    ("holdout com caminho do treino só em outra caixa", M, _holdout_path(TRAIN_PATH.upper()), "E_HOLDOUT_TRAINING"),
    ("holdout com caminho do treino em largura total (NFKC)", M,
     _holdout_path(TRAIN_PATH.replace("train", "ｔｒａｉｎ")), "E_HOLDOUT_TRAINING"),
    ("holdout com caminho do treino em NFD", M,
     _multi(_set("dataset", "files", 0, "path", "harness/dados/ação.jsonl"),
            _holdout_path(unicodedata.normalize("NFD", "harness/dados/ação.jsonl"))), "E_HOLDOUT_TRAINING"),
    ("cópia do treino adicionada como holdout", M,
     lambda d: d["dataset"]["files"].append(dict(d["dataset"]["files"][0], role="holdout")), "E_HOLDOUT_TRAINING"),
    # política de caminho portátil em todos os campos de caminho
    *[("caminho do holdout: " + name, M, _holdout_path(path), "E_INVALID_PATH") for name, path in PATH_REJECTIONS],
    ("config.path com ponto final", M, _set("config", "path", "harness/tests/fixtures/artifacts/config.json."), "E_INVALID_PATH"),
    ("metrics.path com barra invertida", M, _set("metrics", "path", "harness\\metrics.json"), "E_INVALID_PATH"),
    ("artefato com caminho absoluto", M, _set("artifacts", 0, "path", "/tmp/log.txt"), "E_INVALID_PATH"),
    ("caminho longo demais", M, _set("artifacts", 0, "path", "a/" * 2048 + "b"), "E_SIZE"),
    ("evidência com caminho absoluto Windows", R, _set("evidence", 0, "path", "C:/log.txt"), "E_INVALID_PATH"),
    ("evidência com espaço final", R, _set("evidence", 0, "path", "harness/tests/fixtures/artifacts/log.txt "), "E_INVALID_PATH"),
    # texto sem conteúdo significativo (controles, formato, ignoráveis) e controles proibidos
    ("authorization.source só NUL", M, _set("authorization", "source", "\u0000"), "E_MISSING_AUTHORIZATION"),
    ("authorization.source só BEL", M, _set("authorization", "source", "\u0007"), "E_MISSING_AUTHORIZATION"),
    ("authorization.source só soft hyphen", M, _set("authorization", "source", "\u00ad"), "E_MISSING_AUTHORIZATION"),
    ("authorization.source só RLO", M, _set("authorization", "source", "\u202e"), "E_MISSING_AUTHORIZATION"),
    ("authorization.source só MVS", M, _set("authorization", "source", "\u180e"), "E_MISSING_AUTHORIZATION"),
    ("authorization.source só NEL (U+0085)", M, _set("authorization", "source", "\u0085"), "E_MISSING_AUTHORIZATION"),
    ("authorization.source só U+001C", M, _set("authorization", "source", "\u001c"), "E_MISSING_AUTHORIZATION"),
    ("authorization.source só seletor de variação e CGJ", M, _set("authorization", "source", "\ufe0f\u034f"), "E_MISSING_AUTHORIZATION"),
    ("authorization.source só preenchedor Hangul", M, _set("authorization", "source", "\u3164"), "E_MISSING_AUTHORIZATION"),
    ("authorization.source só braille em branco", M, _set("authorization", "source", "\u2800"), "E_MISSING_AUTHORIZATION"),
    ("authorization.source com NUL embutido", M, _set("authorization", "source", "fixture\u0000"), "E_INVALID_FORMAT"),
    ("authorization.source com RLO embutido", M, _set("authorization", "source", "fixture \u202eabc"), "E_INVALID_FORMAT"),
    ("authorization.source com isolate bidi", M, _set("authorization", "source", "fixture \u2066abc\u2069"), "E_INVALID_FORMAT"),
    ("authorization.source com NEL embutido", M, _set("authorization", "source", "a\u0085b"), "E_INVALID_FORMAT"),
    ("authorization.source com U+001C embutido", M, _set("authorization", "source", "a\u001cb"), "E_INVALID_FORMAT"),
    ("spec.hypothesis com BEL", S, _set("hypothesis", "fixture\u0007"), "E_INVALID_FORMAT"),
    ("reviewer.identity só NUL", R, _set("reviewer", "identity", "\u0000"), "E_SIZE"),
    ("reviewer.identity só soft hyphen", R, _set("reviewer", "identity", "\u00ad"), "E_SIZE"),
    ("reviewer.identity só RLO", R, _set("reviewer", "identity", "\u202e"), "E_SIZE"),
    ("reviewer.identity só MVS", R, _set("reviewer", "identity", "\u180e"), "E_SIZE"),
    ("metrics_planned só MVS", M, _set("metrics_planned", ["\u180e"]), "E_MISSING_METRIC"),
    ("spec gate metric só soft hyphen", S, _set("gates", 0, "metric", "\u00ad"), "E_SIZE"),
    # gramática de nomes/identificadores: nenhum controle, formato ou ignorável, mesmo embutido
    ("reviewer.identity com ZWSP embutido", R, _set("reviewer", "identity", "fixture-\u200bexecutor"), "E_INVALID_FORMAT"),
    ("reviewer.identity com NUL embutido", R, _set("reviewer", "identity", "fixture-\u0000executor"), "E_INVALID_FORMAT"),
    ("reviewer.identity com tab", R, _set("reviewer", "identity", "fixture\treviewer"), "E_INVALID_FORMAT"),
    ("reviewer.identity com seletor de variação", R, _set("reviewer", "identity", "fixture-executor\ufe0f"), "E_INVALID_FORMAT"),
    ("executor.model com BOM", R, _set("executor", "model", "\ufefffixture-model-b"), "E_INVALID_FORMAT"),
    ("metrics_planned com NUL", M, _set("metrics_planned", ["metric_a\u0000"]), "E_INVALID_FORMAT"),
    ("metrics.names com BOM", M, _set("metrics", "names", ["metric_a", "\ufeffmetric_b"]), "E_INVALID_FORMAT"),
    ("dataset.revision com quebra de linha interna", M, _set("dataset", "revision", "r0\nr1"), "E_INVALID_FORMAT"),
    # canonicalização também remove ignoráveis fora do BMP, que o pattern (só BMP) não cobre
    ("revisor igual ao executor (tag Unicode fora do BMP)", R,
     _set("reviewer", "identity", "fixture-\U000e0041executor"), "E_REVIEWER_NOT_INDEPENDENT"),
    ("revisor igual ao executor (seletor de variação suplementar)", R,
     _set("reviewer", "identity", "fixture-executor\U000e0100"), "E_REVIEWER_NOT_INDEPENDENT"),
    # surrogate isolado (Unicode inválido) pela API, em chave, valor, métrica, identidade e extensão
    ("surrogate: chave desconhecida", M, _set("\ud800", 1), "E_INVALID_UNICODE"),
    ("surrogate: métrica planejada", M, _set("metrics_planned", ["\ud800"]), "E_INVALID_UNICODE"),
    ("surrogate: source", M, _set("authorization", "source", "\ud800"), "E_INVALID_UNICODE"),
    ("surrogate: extensão x-", M, _set("x-note", {"k": "a\udfff"}), "E_INVALID_UNICODE"),
    ("surrogate: chave de extensão", M, _set("x-\udc00", 1), "E_INVALID_UNICODE"),
    ("surrogate: reviewer.identity", R, _set("reviewer", "identity", "fixture-\udbffexecutor"), "E_INVALID_UNICODE"),
]

# (nome, fixture-base, mutação, status esperado): variações que devem continuar válidas.
ACCEPTED = [
    ("01 aceita C0-C6", M, _multi(_set("experiment", "01"), _set("legacy_checkpoint", "C3")), v.STATUS_OK),
    ("CUDA com autorização", M, _multi(_set("hardware", "device", "cuda"), _set("authorization", "gpu_authorized", True)), v.STATUS_OK),
    ("consumo igual ao limite", M, _set("observed", "steps", 30), v.STATUS_OK),
    ("campo x- de extensão", M, _set("x-note", "livre"), v.STATUS_OK),
    ("RUNNING é PENDENTE", M, _multi(_set("run_state", "RUNNING"), _del("metrics")), v.STATUS_PENDENTE),
    ("BLOCKED com reason", F, _set("run_state", "BLOCKED"), v.STATUS_OK),
    ("INVALIDATED com reason", F, _set("run_state", "INVALIDATED"), v.STATUS_OK),
    ("GO com PASS", R, _set("promotion", "GO"), v.STATUS_OK),
    ("INCONCLUSIVO", R, _multi(_set("verdict", "INCONCLUSIVO"), _set("promotion", "INCONCLUSIVO")), v.STATUS_OK),
    ("spec 01 com C5", S, _multi(_set("experiment", "01"), _set("legacy_checkpoint", "C5")), v.STATUS_OK),
    # integer como no draft: 3.0 é inteiro; seconds/cost fracionários continuam válidos
    ("issue 3.0 é inteiro (draft)", M, _set("issue", 3.0), v.STATUS_OK),
    ("max_steps 30.0 é inteiro (draft)", M, _set("authorization", "max_steps", 30.0), v.STATUS_OK),
    ("seconds e cost fracionários", M,
     _multi(_set("authorization", "max_cost", 0.5), _set("observed", "cost", 0.25), _set("observed", "seconds", 12.5)), v.STATUS_OK),
    ("texto com espaço interno e Unicode", M, _set("authorization", "source", " issue #3 — autorização declarada "), v.STATUS_OK),
    # decisão de contrato: ausência em observed é "não informado", não zero; artifacts pode ser lista vazia
    ("COMPLETED com artifacts vazio", M, _set("artifacts", []), v.STATUS_OK),
    ("COMPLETED sem observed.cost/retries (fixture já os omite)", M, lambda d: None, v.STATUS_OK),
    ("holdout e treino com hash e caminho distintos", M, _set("dataset", "files", 1, "sha256", "d5" * 32), v.STATUS_OK),
    ("mesmo hash em validation e treino não é colisão com holdout", M,
     _multi(_set("dataset", "files", 1, "role", "validation"), _set("dataset", "files", 1, "sha256", load("valid", M)["dataset"]["files"][0]["sha256"])), v.STATUS_OK),
    # caminhos portáveis legítimos continuam aceitos (a política não é só lista de bloqueio genérica)
    *[("caminho aceito: " + p, M, _holdout_path(p), v.STATUS_OK) for p in (
        "harness/dados/ação.jsonl", "harness/.holdout.jsonl", "harness/a.b/c.d.jsonl", "harness/a b/c.jsonl",
        "harness/console.txt", "harness/nul_x.txt", "harness/com10.txt", "harness/auxiliar", "harness/a~b.jsonl",
        "harness/train.jsonl.bak")],
    # Unicode válido: par de surrogates (emoji), texto fora do BMP e identidade com acento
    ("Unicode válido fora do BMP", M, _set("authorization", "source", "autorização declarada \U0001F600 𝔸"), v.STATUS_OK),
    ("identidade distinta com acento", R, _set("reviewer", "identity", "revisora-joão"), v.STATUS_OK),
]

# Divergências deliberadas em relação ao draft/jsonschema, fora da paridade diferencial.
_DRAFT_DIVERGENCE_PREFIXES = ("não finito", "sha256 com quebra de linha final")


class FixtureTests(unittest.TestCase):
    def test_valid_fixtures(self):
        for name, expected in VALID_EXPECTED.items():
            with self.subTest(name):
                result = v.validate_document(load("valid", name))
                self.assertEqual(result["errors"], [])
                self.assertEqual(result["status"], expected)

    def test_invalid_fixtures(self):
        for name, code in INVALID_EXPECTED.items():
            with self.subTest(name):
                result = v.validate_file(FIXTURES / "invalid" / name)
                self.assertEqual(result["status"], v.STATUS_FAIL)
                self.assertIn(code, [e["code"] for e in result["errors"]])

    def test_no_orphan_fixtures(self):
        self.assertEqual({p.name for p in (FIXTURES / "valid").glob("*.json")}, set(VALID_EXPECTED))
        self.assertEqual({p.name for p in (FIXTURES / "invalid").glob("*.json")}, set(INVALID_EXPECTED))

    def test_fixtures_are_marked_provisional(self):
        for path in FIXTURES.glob("valid/*.json"):
            self.assertIs(load("valid", path.name).get("x-provisional"), True, path.name)

    def test_planned_pending_has_reasons_and_failed_has_none(self):
        pending = v.validate_document(load("valid", "run_manifest_planned.json"))
        self.assertEqual(pending["status"], v.STATUS_PENDENTE)
        self.assertTrue(pending["pending"])
        failed = v.validate_file(FIXTURES / "invalid" / "run_manifest_missing_metric.json")
        self.assertEqual(failed["pending"], [])


class MutationTests(unittest.TestCase):
    def test_rejections(self):
        used = set()
        for name, base, mutate, code in MUTATIONS:
            with self.subTest(name):
                doc = copy.deepcopy(load("valid", base))
                mutate(doc)
                kind = "run_manifest" if name == "tipo trocado" else None
                result = v.validate_document(doc, kind)
                self.assertEqual(result["status"], v.STATUS_FAIL)
                codes = [e["code"] for e in result["errors"]]
                self.assertIn(code, codes)
                used.update(codes)
        for code in used:
            self.assertIn(code, v.ERROR_CODES)

    def test_accepted_variants(self):
        for name, base, mutate, status in ACCEPTED:
            with self.subTest(name):
                doc = copy.deepcopy(load("valid", base))
                mutate(doc)
                result = v.validate_document(doc)
                self.assertEqual(result["errors"], [])
                self.assertEqual(result["status"], status)

    def test_pending_is_not_fail_and_fail_is_not_pending(self):
        planned = load("valid", "run_manifest_planned.json")
        self.assertEqual(v.validate_document(planned)["status"], v.STATUS_PENDENTE)
        broken = copy.deepcopy(planned)
        del broken["config"]["sha256"]
        self.assertEqual(v.validate_document(broken)["status"], v.STATUS_FAIL)

    def test_kind_flag_mismatch(self):
        result = v.validate_document(load("valid", R), "run_manifest")
        self.assertEqual(result["status"], v.STATUS_FAIL)
        self.assertEqual(result["errors"][0]["code"], "E_KIND_MISMATCH")

    def test_non_object_document_fails(self):
        for doc in ([], "texto", 3, None):
            with self.subTest(repr(doc)):
                self.assertEqual(v.validate_document(doc)["status"], v.STATUS_FAIL)

    def _validate_text(self, text, kind=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.json"
            path.write_text(text, encoding="utf-8")
            return v.validate_file(path, kind)

    def test_duplicate_keys_nan_and_overflow_rejected(self):
        for text in ['{"a": 1, "a": 2}', '{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}',
                     '{"a": 1e999}', '{"a": -1e999}', '{"a": 1E400}', '{"a": [0, 1.5e999]}']:
            with self.subTest(text):
                result = self._validate_text(text)
                self.assertEqual(result["status"], v.STATUS_FAIL)
                self.assertEqual(result["errors"][0]["code"], "E_INVALID_JSON", text)

    def test_number_range_policy_is_exact_without_rounding(self):
        # Política (R2-01): número do JSON bruto é Decimal exato, limitado à faixa de double normal. Underflow não vira
        # 0.0 em silêncio (1e-999 > 0 = max_cost seria aceito por consumidor float): é rejeitado, como o overflow.
        for text in ("1.7976931348623157e308", "-1.7976931348623157e308", "2.2250738585072014e-308",
                     "-2.2250738585072014e-308", "-0.0", "0E-999", "1e-300", "9007199254740993.0"):
            with self.subTest(text):
                value = v.load_json_strict(self._write_tmp('{"a": %s}' % text))["a"]
                self.assertIsInstance(value, Decimal)
                self.assertEqual(value, Decimal(text))  # sem arredondamento binário
        self.assertNotEqual(v.load_json_strict(self._write_tmp('{"a": 1e-300}'))["a"], 0)
        for text in ("1e-999", "-1e-999", "5e-324", "-5e-324", "2.225073858507201e-308",
                     "1.7976931348623158e308",  # float arredonda para DBL_MAX; o valor exato excede
                     "900." + "0" * 400):  # limite de recurso: mais de 400 caracteres, mesmo valendo 900
            with self.subTest(text):
                result = self._validate_text('{"a": %s}' % text)
                self.assertEqual(result["errors"][0]["code"], "E_INVALID_JSON", text)

    def _raw(self, fixture, *replacements):
        text = (FIXTURES / "valid" / fixture).read_text(encoding="utf-8")
        for old, new in replacements:
            self.assertEqual(text.count(old), 1, old)  # a substituição realmente ocorre, uma vez
            text = text.replace(old, new)
        return text

    def test_raw_json_limits_and_counters_are_exact(self):
        """R2-01 via JSON bruto (não dict float): limites, contadores, sinal e seed sem perda numérica."""
        obs_cost = lambda c: ('"seconds": 0\n', '"seconds": 0,\n    "cost": %s\n' % c)  # noqa: E731
        cases = [
            ("cost 1e-999 com max_cost 0", M, [obs_cost("1e-999")], "E_INVALID_JSON"),
            ("max_cost -1e-999", M, [('"max_cost": 0', '"max_cost": -1e-999')], "E_INVALID_JSON"),
            ("observed.steps -1e-999", M, [('"steps": 0', '"steps": -1e-999')], "E_INVALID_JSON"),
            ("seed -1e-999", M, [('"seed": 3407', '"seed": -1e-999')], "E_INVALID_JSON"),
            ("threshold 1e-999 não vira zero", S, [('"threshold": 1', '"threshold": 1e-999')], "E_INVALID_JSON"),
            ("steps 0.99999999999999999", M, [('"steps": 0', '"steps": 0.99999999999999999')], "E_TYPE"),
            ("steps 30.000000000000001", M, [('"steps": 0', '"steps": 30.000000000000001')], "E_TYPE"),
            ("max_steps 30.000000000000001", M, [('"max_steps": 30', '"max_steps": 30.000000000000001')], "E_TYPE"),
            ("seed 3407.0000000000000001", M, [('"seed": 3407', '"seed": 3407.0000000000000001')], "E_TYPE"),
            ("seed -0.5", M, [('"seed": 3407', '"seed": -0.5')], "E_TYPE"),
            ("seconds 900.00000000000001 > 900", M, [('"seconds": 0', '"seconds": 900.00000000000001')],
             "E_BUDGET_EXCEEDED"),
            ("cost 1e-19 > max_cost 0", M, [obs_cost("1e-19")], "E_BUDGET_EXCEEDED"),
            ("steps 3.1e1 > 30", M, [('"steps": 0', '"steps": 3.1e1')], "E_BUDGET_EXCEEDED"),
            ("max_cost -1e-19", M, [('"max_cost": 0', '"max_cost": -1e-19')], "E_RANGE"),
        ]
        for name, base, repl, code in cases:
            with self.subTest(name):
                result = self._validate_text(self._raw(base, *repl))
                self.assertEqual(result["status"], v.STATUS_FAIL)
                self.assertIn(code, [e["code"] for e in result["errors"]])

    def test_raw_json_integral_and_boundary_values_accepted(self):
        cases = [
            ("issue 3.0 (draft)", M, [('"issue": 3,', '"issue": 3.0,')], v.STATUS_OK),
            ("max_steps 30.000", M, [('"max_steps": 30', '"max_steps": 30.000')], v.STATUS_OK),
            ("steps 3e1 igual ao limite", M, [('"steps": 0', '"steps": 3e1')], v.STATUS_OK),
            ("seconds 900.0 igual ao limite", M, [('"seconds": 0', '"seconds": 900.0')], v.STATUS_OK),
            ("max_cost -0.0", M, [('"max_cost": 0', '"max_cost": -0.0')], v.STATUS_OK),
            ("seed 9007199254740993.0", M, [('"seed": 3407', '"seed": 9007199254740993.0')], v.STATUS_OK),
            ("threshold 1e-300", S, [('"threshold": 1', '"threshold": 1e-300')], v.STATUS_OK),
        ]
        for name, base, repl, status in cases:
            with self.subTest(name):
                result = self._validate_text(self._raw(base, *repl))
                self.assertEqual(result["errors"], [])
                self.assertEqual(result["status"], status)
        seed = v.load_json_strict(self._write_tmp(self._raw(M, ('"seed": 3407', '"seed": 9007199254740993.0'))))["seed"]
        self.assertEqual(seed, 9007199254740993)  # float daria 9007199254740992
        self.assertNotEqual(seed, 9007199254740992)

    def test_api_numbers_are_checked_like_raw_json(self):
        """Documento montado pela API (Decimal/float) segue a mesma política do JSON bruto."""
        cases = [
            ("Decimal steps fracionário", _set("observed", "steps", Decimal("30.000000000000001")), "E_TYPE"),
            ("Decimal seconds acima", _set("observed", "seconds", Decimal("900.00000000000001")), "E_BUDGET_EXCEEDED"),
            ("Decimal cost mínimo positivo", _set("observed", "cost", Decimal("1e-19")), "E_BUDGET_EXCEEDED"),
            ("Decimal underflow", _set("authorization", "max_cost", Decimal("1e-999")), "E_RANGE"),
            ("Decimal underflow negativo", _set("seed", Decimal("-1e-999")), "E_RANGE"),
            ("float subnormal", _set("authorization", "max_seconds", 5e-324), "E_RANGE"),
            ("Decimal overflow", _set("authorization", "max_seconds", Decimal("1e999")), "E_RANGE"),
            ("int overflow", _set("authorization", "max_tokens", 10 ** 400), "E_RANGE"),
            ("Decimal NaN", _set("authorization", "max_cost", Decimal("NaN")), "E_NON_FINITE"),
            ("Decimal Infinity em x-", _set("x-note", [Decimal("-Infinity")]), "E_NON_FINITE"),
        ]
        for name, mutate, code in cases:
            with self.subTest(name):
                doc = copy.deepcopy(load("valid", M))
                mutate(doc)
                self.assertIn(code, [e["code"] for e in v.validate_document(doc)["errors"]])
        doc = copy.deepcopy(load("valid", M))
        doc["authorization"]["max_steps"] = Decimal("30.0")
        doc["seed"] = Decimal("9007199254740993.0")
        self.assertEqual(v.validate_document(doc)["status"], v.STATUS_OK)

    def test_isolated_surrogates_rejected_in_raw_json(self):
        """F07/R2-02: surrogate isolado (escape JSON) em chave, valor, métrica e extensão é FAIL estruturado."""
        cases = [
            ("chave desconhecida", '"issue": 3,', '"issue": 3, "\\ud800": 1,', "/\ud800"),
            ("métrica planejada", '"metric_a",\n    "metric_b"\n  ],\n  "observed"',
             '"\\ud800",\n    "metric_b"\n  ],\n  "observed"', "/metrics_planned/0"),
            ("source", '"fixture: sem autorização real"', '"fixture \\ud800"', "/authorization/source"),
            ("extensão x-", '"x-provisional": true,', '"x-provisional": true, "x-note": "\\udfff",', "/x-note"),
            ("chave de extensão", '"x-provisional": true,', '"x-provisional": true, "x-\\udc00": 1,', "/x-\udc00"),
        ]
        for name, old, new, path in cases:
            with self.subTest(name):
                result = self._validate_text(self._raw(M, (old, new)))
                self.assertEqual(result["status"], v.STATUS_FAIL)
                self.assertIn(("E_INVALID_UNICODE", path), [(e["code"], e["path"]) for e in result["errors"]])
        # par de surrogates válido (emoji) é Unicode válido e continua aceito
        ok = self._validate_text(self._raw(M, ('"fixture: sem autorização real"', '"fixture \\ud83d\\ude00 ok"')))
        self.assertEqual((ok["status"], ok["errors"]), (v.STATUS_OK, []))

    def _write_tmp(self, text):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = Path(d.name) / "doc.json"
        path.write_text(text, encoding="utf-8")
        return path

    def test_overflow_in_limits_and_threshold_fails_via_file(self):
        manifest = (FIXTURES / "valid" / M).read_text(encoding="utf-8")
        spec = (FIXTURES / "valid" / S).read_text(encoding="utf-8")
        cases = [
            (manifest.replace('"max_steps": 30', '"max_steps": 1e999'), None),
            (manifest.replace('"max_cost": 0', '"max_cost": -1e999'), None),
            (manifest.replace('"seconds": 0', '"seconds": 1e999'), None),
            (spec.replace('"threshold": 1', '"threshold": 1e999'), None),
            (spec.replace('"max_tokens": 1000', '"max_tokens": 1e999'), None),
        ]
        for i, (text, kind) in enumerate(cases):
            with self.subTest(i):
                self.assertIn("e999", text)  # a substituição realmente ocorreu
                result = self._validate_text(text, kind)
                self.assertEqual(result["status"], v.STATUS_FAIL)
                self.assertEqual(result["errors"][0]["code"], "E_INVALID_JSON")

    def test_non_finite_reported_with_path_even_in_extension(self):
        doc = copy.deepcopy(load("valid", M))
        doc["x-note"] = {"k": [float("-inf")]}
        result = v.validate_document(doc)
        self.assertEqual([(e["code"], e["path"]) for e in result["errors"]], [("E_NON_FINITE", "/x-note/k/0")])

    def test_holdout_collision_reports_both_indexes(self):
        doc = copy.deepcopy(load("valid", M))
        doc["dataset"]["files"].append(dict(doc["dataset"]["files"][0], role="holdout"))
        errors = v.validate_document(doc)["errors"]
        self.assertEqual([(e["code"], e["path"]) for e in errors], [("E_HOLDOUT_TRAINING", "/dataset/files/2")])
        self.assertIn("files/0", errors[0]["message"])

    def test_holdout_collision_checked_for_pending_manifest(self):
        doc = copy.deepcopy(load("valid", "run_manifest_planned.json"))
        files = doc["dataset"]["files"]
        train = next(f for f in files if f["role"] == "train")
        files.append(dict(train, role="holdout"))
        result = v.validate_document(doc)
        self.assertEqual(result["status"], v.STATUS_FAIL)
        self.assertIn("E_HOLDOUT_TRAINING", [e["code"] for e in result["errors"]])

    def test_budget_unknown_is_not_zero_and_not_proof(self):
        # Contrato: observed.cost/retries ausentes = não informado. Nada é inferido nem acusado.
        doc = load("valid", M)
        self.assertNotIn("cost", doc["observed"])
        result = v.validate_document(doc)
        self.assertEqual(result["status"], v.STATUS_OK)
        self.assertEqual([e for e in result["errors"] if e["code"] == "E_BUDGET_EXCEEDED"], [])

    def test_missing_file_fails(self):
        result = v.validate_file(FIXTURES / "nao-existe.json")
        self.assertEqual(result["errors"][0]["code"], "E_INVALID_JSON")


class ContractTests(unittest.TestCase):
    def test_versioned_schema_files_match_registry(self):
        for kind, versions in v.SCHEMA_FILES.items():
            for version, filename in versions.items():
                schema = json.loads((SCHEMAS / filename).read_text(encoding="utf-8"))
                self.assertEqual(schema["properties"]["schema_version"]["const"], "%s/%s" % (kind, version))
                self.assertEqual(schema["$id"], "urn:engmath:schema:%s:%s" % (kind, version))
                self.assertIn(".v%s." % version, filename)

    def test_required_fields_contract(self):
        manifest = v.load_schema("run_manifest")
        for field in ("commit", "dataset", "config", "authorization", "metrics_planned", "run_state", "seed"):
            self.assertIn(field, manifest["required"])
        self.assertEqual(
            manifest["properties"]["run_state"]["enum"],
            ["PLANNED", "RUNNING", "COMPLETED", "FAILED", "BLOCKED", "INVALIDATED"],
        )
        review = v.load_schema("review")
        self.assertEqual(review["properties"]["verdict"]["enum"],
                         ["PASS", "NEEDS_CHANGES", "BLOCKED", "INVALIDATED", "INCONCLUSIVO"])
        self.assertEqual(review["properties"]["promotion"]["enum"], ["GO", "NO-GO", "INCONCLUSIVO"])
        spec = v.load_schema("experiment_spec")
        for field in ("id", "hypothesis", "dataset_revision", "model_revision", "config_hash", "baseline", "budget", "gates"):
            self.assertIn(field, spec["required"])

    def test_validation_status_vocabulary_is_disjoint_from_other_enums(self):
        statuses = {v.STATUS_OK, v.STATUS_PENDENTE, v.STATUS_FAIL}
        for kind in v.SCHEMA_FILES:
            for name, prop in v.load_schema(kind)["properties"].items():
                self.assertFalse(statuses & set(prop.get("enum", [])), "%s.%s" % (kind, name))

    def test_all_schemas_use_supported_keywords(self):
        for kind in v.SCHEMA_FILES:
            # SchemaError seria levantado para palavra-chave fora do subconjunto.
            minischema.validate({}, v.load_schema(kind))
            minischema.validate({"schema_version": "x"}, v.load_schema(kind))

    def test_every_keyword_in_every_subschema_is_supported(self):
        """Inspeção recursiva independente do minischema, sem depender de a instância visitar o ramo."""
        supported = minischema._KEYWORDS | minischema._ANNOTATIONS
        containers = {"properties", "patternProperties", "$defs"}
        singles = {"items", "additionalProperties", "if", "then", "else"}

        def walk(node, where):
            if not isinstance(node, dict):
                return
            for key, value in node.items():
                if not (key in supported or key.startswith("x-")):
                    self.fail("%s: palavra-chave não suportada %r" % (where, key))
                if key in containers:
                    for name, sub in value.items():
                        walk(sub, "%s/%s/%s" % (where, key, name))
                elif key in singles:
                    walk(value, "%s/%s" % (where, key))
                elif key == "allOf":
                    for i, sub in enumerate(value):
                        walk(sub, "%s/allOf/%d" % (where, i))

        for kind in v.SCHEMA_FILES:
            walk(v.load_schema(kind), kind)

    def test_blank_text_pattern_and_integer_counters_in_all_schemas(self):
        for kind in v.SCHEMA_FILES:
            text = v.load_schema(kind)["$defs"]["text"]
            self.assertEqual(text["pattern"], v.NONBLANK_PATTERN, kind)
            self.assertEqual(text["minLength"], 1, kind)
        for kind in ("run_manifest", "experiment_spec"):
            defs = v.load_schema(kind)["$defs"]
            self.assertEqual(defs["count"], {"type": "integer", "minimum": 0}, kind)
            self.assertEqual(defs["limit"]["type"], "number", kind)

    def test_text_name_path_patterns_match_published_constants(self):
        for kind in v.SCHEMA_FILES:
            defs = v.load_schema(kind)["$defs"]
            self.assertEqual(defs["text"]["allOf"], [{"pattern": v.TEXT_CHARS_PATTERN}], kind)
            self.assertEqual((defs["name"]["pattern"], defs["name"]["minLength"]), (v.NONBLANK_PATTERN, 1), kind)
            self.assertEqual(defs["name"]["allOf"], [{"pattern": v.NAME_CHARS_PATTERN}], kind)
        for kind in ("run_manifest", "review"):
            path = v.load_schema(kind)["$defs"]["path"]
            self.assertEqual(path["pattern"], v.NONBLANK_PATTERN, kind)
            self.assertEqual([p["pattern"] for p in path["allOf"]], list(v.PATH_PATTERNS), kind)
            self.assertEqual(path["maxLength"], v.PATH_MAX_LENGTH, kind)

    def test_patterns_use_only_ecma_and_python_identical_syntax(self):
        """R2-06: sem \\s, \\d, \\w, \\b, \\p nem '.' fora de classe, cujo significado difere entre ECMA-262 e Python re.

        Só escapes \\uXXXX (BMP), \\\\ e \\$; o conjunto de caracteres de cada classe fica explícito no contrato.
        """
        allowed_escape = re.compile(r"\\(?:u[0-9a-f]{4}|\\|\$)")

        def patterns(node):
            if isinstance(node, dict):
                for key, value in node.items():
                    if key == "pattern":
                        yield value
                    elif key == "patternProperties":
                        yield from value
                        yield from patterns(value)
                    else:
                        yield from patterns(value)
            elif isinstance(node, list):
                for value in node:
                    yield from patterns(value)

        for kind in v.SCHEMA_FILES:
            found = list(patterns(v.load_schema(kind)))
            self.assertTrue(found, kind)
            for pattern in found:
                i, in_class = 0, False
                while i < len(pattern):
                    ch = pattern[i]
                    if ch == "\\":
                        m = allowed_escape.match(pattern, i)
                        self.assertIsNotNone(m, "%s: escape não portátil em %r" % (kind, pattern[i:i + 6]))
                        i = m.end()
                        continue
                    if ch == "[":
                        in_class = True
                    elif ch == "]":
                        in_class = False
                    elif ch == "." and not in_class:
                        self.fail("%s: '.' fora de classe em %r" % (kind, pattern))
                    i += 1

    def test_ecma_whitespace_differences_are_explicit(self):
        """U+0085 e U+001C não são \\s no ECMA-262, mas são em Python: o contrato os lista explicitamente."""
        for ch in ("\u0085", "\u001c", "᠎", "﻿", "​"):
            with self.subTest(hex(ord(ch))):
                self.assertIsNone(re.search(v.NONBLANK_PATTERN, ch))
                self.assertIsNone(re.search(minischema._ecma_pattern(v.NAME_CHARS_PATTERN), "a" + ch + "b"))
        for ch in ("\u0085", "\u001c"):
            self.assertIsNone(re.search(minischema._ecma_pattern(v.TEXT_CHARS_PATTERN), "a" + ch + "b"))
        # tab/LF/CR continuam permitidos em texto livre, não em nomes
        self.assertIsNotNone(re.search(minischema._ecma_pattern(v.TEXT_CHARS_PATTERN), "a\tb\nc\r\nd"))
        self.assertIsNone(re.search(minischema._ecma_pattern(v.NAME_CHARS_PATTERN), "a\tb"))

    def test_error_codes_documented(self):
        for code in ("E_NON_FINITE", "E_HOLDOUT_TRAINING", "E_INVALID_JSON"):
            self.assertIn(code, v.ERROR_CODES)


@unittest.skipIf(jsonschema is None, "jsonschema ausente: paridade com o draft 2020-12 não verificada aqui")
class DraftParityTests(unittest.TestCase):
    KIND = {M: "run_manifest", F: "run_manifest", S: "experiment_spec", R: "review"}

    def test_schemas_are_valid_draft_2020_12(self):
        for kind in v.SCHEMA_FILES:
            jsonschema.Draft202012Validator.check_schema(v.load_schema(kind))

    def test_structural_validity_matches_draft_on_corpus(self):
        """Mesma aceitação/rejeição estrutural que o draft; regras procedurais extras ficam fora (ver README)."""
        for name, base, mutate, _ in MUTATIONS + ACCEPTED:
            if name.startswith(_DRAFT_DIVERGENCE_PREFIXES):
                continue
            with self.subTest(name):
                doc = copy.deepcopy(load("valid", base))
                mutate(doc)
                schema = v.load_schema(self.KIND[base])
                draft = list(jsonschema.Draft202012Validator(schema).iter_errors(doc))
                self.assertEqual(bool(minischema.validate(doc, schema)), bool(draft), [e.message for e in draft])

    def test_valid_fixtures_accepted_by_draft(self):
        for name in VALID_EXPECTED:
            doc = load("valid", name)
            kind = v.validate_document(doc)["kind"]
            self.assertEqual(list(jsonschema.Draft202012Validator(v.load_schema(kind)).iter_errors(doc)), [], name)


class MiniSchemaTests(unittest.TestCase):
    def test_unknown_keyword_raises(self):
        with self.assertRaises(minischema.SchemaError):
            minischema.validate(1, {"multipleOf": 2})

    def test_bool_is_not_integer_or_number(self):
        self.assertTrue(minischema.validate(True, {"type": "integer"}))
        self.assertTrue(minischema.validate(True, {"type": "number"}))
        self.assertFalse(minischema.validate(1, {"type": "integer"}))

    def test_bool_and_int_consts_are_distinct(self):
        self.assertTrue(minischema.validate(1, {"const": True}))
        self.assertTrue(minischema.validate(0, {"enum": [False]}))

    def test_pattern_rejects_trailing_newline(self):
        self.assertTrue(minischema.validate("ab\n", {"pattern": "^ab$"}))
        self.assertFalse(minischema.validate("ab", {"pattern": "^ab$"}))

    def test_if_then_else(self):
        schema = {"if": {"required": ["a"]}, "then": {"required": ["b"]}, "else": {"required": ["c"]}}
        self.assertFalse(minischema.validate({"a": 1, "b": 1}, schema))
        self.assertTrue(minischema.validate({"a": 1}, schema))
        self.assertFalse(minischema.validate({"c": 1}, schema))
        self.assertTrue(minischema.validate({}, schema))

    def test_integer_follows_draft_but_not_bool_or_fraction(self):
        self.assertFalse(minischema.validate(3.0, {"type": "integer"}))
        self.assertTrue(minischema.validate(3.5, {"type": "integer"}))
        self.assertTrue(minischema.validate(True, {"type": "integer"}))
        self.assertTrue(minischema.validate(float("inf"), {"type": "integer"}))

    def test_non_finite_is_not_a_number(self):
        for bad in (float("inf"), float("-inf"), float("nan")):
            self.assertTrue(minischema.validate(bad, {"type": "number"}), bad)
            self.assertTrue(minischema.validate(bad, {"type": ["number", "null"]}), bad)
        self.assertFalse(minischema.validate(1.5, {"type": "number", "minimum": 0}))

    def test_pattern_is_search_not_full_match_and_dollar_means_end(self):
        self.assertFalse(minischema.validate("  x ", {"pattern": "\\S"}))
        self.assertTrue(minischema.validate("   ", {"pattern": "\\S"}))
        self.assertFalse(minischema.validate("a$b", {"pattern": "[$]"}))
        self.assertTrue(minischema.validate("ab\n", {"pattern": "b$"}))
        self.assertFalse(minischema.validate("ab", {"pattern": "b$"}))
        self.assertFalse(minischema.validate("a$", {"pattern": "\\$$"}))

    def test_unique_items_follows_json_equality(self):
        self.assertTrue(minischema.validate([1, 1.0], {"uniqueItems": True}))
        self.assertFalse(minischema.validate([True, 1], {"uniqueItems": True}))
        self.assertFalse(minischema.validate([{"a": 1}, {"a": True}], {"uniqueItems": True}))
        self.assertTrue(minischema.validate([{"a": 1, "b": 2}, {"b": 2, "a": 1}], {"uniqueItems": True}))

    def test_unsupported_keyword_in_unvisited_branch_raises(self):
        branches = [
            {"$defs": {"x": {"multipleOf": 2}}},
            {"properties": {"a": {"format": "uri"}}},
            {"patternProperties": {"^x": {"not": {}}}},
            {"items": {"minProperties": 1}},
            {"additionalProperties": {"dependentRequired": {}}},
            {"allOf": [{"oneOf": []}]},
            {"if": {"required": ["a"]}, "then": {"anyOf": []}},
            {"if": {"required": ["a"]}, "else": {"contains": {}}},
        ]
        for schema in branches:
            with self.subTest(schema):
                with self.assertRaises(minischema.SchemaError):
                    minischema.validate({}, schema)  # instância vazia não visita o ramo

    def test_additional_properties_and_pattern_properties(self):
        schema = {"additionalProperties": False, "patternProperties": {"^x-": {}}, "properties": {"a": {}}}
        self.assertFalse(minischema.validate({"a": 1, "x-b": 2}, schema))
        self.assertTrue(minischema.validate({"a": 1, "b": 2}, schema))


if __name__ == "__main__":
    unittest.main()
