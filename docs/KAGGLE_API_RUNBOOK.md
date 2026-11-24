# Kaggle API Runbook — EngMath-01

## 1. Requisitos no computador do agente (fora do Kaggle)

- Python 3.11+ e terminal Linux/WSL2/Windows; `pip install --upgrade kaggle`.
- Conta Kaggle com notebook GPU habilitado (possivelmente requer verificação/limites de conta), quota e Internet permitidos na sessão.
- Autenticação **fora do repositório**: `kaggle auth login` (OAuth) ou `KAGGLE_API_TOKEN` no gerenciador de segredos. `~/.kaggle/kaggle.json` legado é alternativa (`chmod 600`). Não coloque token em markdown, output, zip, notebook, issue ou histórico do shell.
- Opções de GPU mudam segundo disponibilidade da conta: `NvidiaTeslaT4` = T4 ×2; **VRAM não soma automaticamente**. Um único processo usa GPU 0 por padrão; monitorar `nvidia-smi`.

## 2. Comandos recomendados — execução inicial

```bash
# Na raiz do engmath_01:
python -m unittest discover -s tests -v
python scripts/kaggle_ops.py selftest
kaggle --version
kaggle quota                      # se disponível na CLI instalada

python scripts/kaggle_ops.py prepare --user <SEU_HANDLE_KAGGLE>
# Confira os arquivos antes de qualquer envio:
# kaggle_job/dataset/dataset-metadata.json
# kaggle_job/kernel/kernel-metadata.json
# kaggle_job/kernel/engmath_agent_api.ipynb

python scripts/kaggle_ops.py upload-dataset
kaggle datasets status <SEU_HANDLE_KAGGLE>/engmath-01-agent-input

# Confirme RUN MODE="smoke" no notebook de staging; executa GPU real
python scripts/kaggle_ops.py push --mode smoke --timeout 14400
python scripts/kaggle_ops.py status
python scripts/kaggle_ops.py logs
# ou: kaggle kernels logs <SEU_HANDLE_KAGGLE>/engmath-01-sol62 --follow
python scripts/kaggle_ops.py download
```

Depois de verificar a quota, execute `python scripts/kaggle_ops.py push --mode train --steps 600 --timeout 43200` para gerar configuração completa e subir **uma nova versão**. Guardar cada resultado sob diretório versionado e informar `owner/kernel/version` ao registrar métricas.

**Atenção:** `kaggle kernels push` **inicia** execução remota. Não use `--no-run` se quer treinar. Evite publicar o mesmo kernel diversas vezes enquanto uma versão ainda está rodando. Não assuma que `kaggle kernels output` retorna diretórios aninhados/artefatos sem checar.

## 3. Estrutura de staging gerada

```
kaggle_job/
  dataset/
    dataset-metadata.json          # id proprietário / slug, CC-BY-NC-SA-4.0
    engmath_01.zip                 # fonte exata enviada ao Kaggle
  kernel/
    kernel-metadata.json           # privado, gpu, internet, T4 x2
    engmath_agent_api.ipynb        # notebook headless (cópia)
  prepared.json                    # IDs, hash do upload e configurações
```

`kaggle_job/` é local e gerado; não versionar saídas nem credenciais. `scripts/kaggle_ops.py prepare` verifica usuario/slug, prepara o zip sob `engmath_01/` e verifica ausência de nomes típicos de credenciais. `upload-dataset`, `push`, `download` executam comandos oficiais; precisam de autenticação.

## 4. Fluxo interno do notebook de API

1. Verifica GPU CUDA e grava ambiente; instala versões de Unsloth/TRL/Transformers v5.
2. Extrai projeto zip e corre testes.
3. Testa baseline na amostra fixa.
4. Treina LoRA FP16 (smoke 20 passos; real 600 por padrão).
5. Gera predições ajustadas, executa `engmath.evaluate` e compara.
6. Salva métricas/manifest/hash, empacota LoRA (`adapter.tar.gz`) e tenta exportação GGUF **somente no modo train**; qualquer falha fica registrada e não é registrada como sucesso.
7. Persiste arquivos sob `/kaggle/working/output` para recuperação por `kernels output`.

A quantização pode ser colocada em segundo kernel se estourar limite de runtime/disco. A meta de 600 passos e avaliação de 100 casos é uma proposta; os limites são adaptados apenas mediante evidência.

## 5. Debug baseado em evidência

- Ver `kaggle kernels status owner/slug` e `kaggle kernels logs owner/slug`.
- Caso `Failed`, identificar a **primeira causa raiz** (credenciais, dataset, GPU, pip/Triton, memória, timeout). Documentar alterações e executar novo smoke.
- Se o kernel não gerar output de GPU, não registrar treino.
- Se T4 não suporta BF16, configurar FP16; não confundir `GPU T4 ×2` com 32 GB unificados.
- Ao converter GGUF, não declarar êxito até ter extensão `.gguf`, tamanho, hash, teste de carregamento e avaliação comparativa.
- Recuperar output e guardar sha256 de cada arquivo (ver `scripts/verify_artifacts.py`).

## 6. Verificação das evidências

```bash
python scripts/kaggle_ops.py download
python scripts/verify_artifacts.py kaggle_job/downloads
```

O verificador não transforma resultado insuficiente em PASS. Se não encontrar `adapter.tar.gz` e métricas, classifica como INCOMPLETO. Se `smoke`, apenas reconhece preparação, não converte o status em sucesso de treino produtivo.

## 7. Referências oficiais (conferidas em 20/11/2026)

- Kaggle CLI: https://github.com/Kaggle/kaggle-cli
- `kaggle kernels push/status/logs/output`: https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md
- `kernel-metadata.json`: https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md
- `kaggle datasets create/version`: https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md
- Login OAuth / tokens: https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/auth.md
- Qwen3.5 FP16 LoRA e GGUF: https://unsloth.ai/docs/models/qwen3.5/fine-tune
- llama.cpp: https://github.com/ggml-org/llama.cpp

## Inicialização após o clone

Na raiz do repositório, execute `python -m engmath.generate --out data --seed 3407` antes da auditoria, da preparação dos arquivos e do envio ao Kaggle.
