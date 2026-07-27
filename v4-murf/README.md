# Murf AI Video Dubbing - English to Portuguese (Brazil)

Aplicacao Python para dublagem automatizada de videos do ingles para portugues brasileiro (pt-BR) usando a API de Dubbing do Murf AI.

## Pre-requisitos

- Python 3.10+
- Conta no [Murf AI](https://murf.ai) com acesso a API de Dubbing
- API Key do **Murf Dub** (diferente da chave de TTS)

## Instalacao

```bash
cd murf-video-dubbing
pip install -r requirements.txt
```

## Configuracao da API Key

Gere sua chave em: https://dub.murf.ai

A chave da API de Dubbing e **diferente** da chave usada para TTS. Certifique-se de usar a chave gerada na plataforma MurfDub.

```bash
export MURFDUB_API_KEY="sua_chave_aqui"
```

Ou passe diretamente via `--api-key` em cada execucao.

## Uso

### Dublar um arquivo local

```bash
python dub_video.py video.mp4
```

### Dublar a partir de uma URL publica

```bash
python dub_video.py --url https://exemplo.com/video.mp4
```

### Prioridade alta e diretorio de saida customizado

```bash
python dub_video.py video.mp4 --priority HIGH --output ./meus_dublados
```

### Criar job sem esperar conclusao

```bash
python dub_video.py video.mp4 --no-wait
```

### Verificar status de um job existente

```bash
python dub_video.py --status JOB_ID_AQUI
```

### Usar webhook para notificacao assincrona

```bash
python dub_video.py video.mp4 --webhook-url https://meuservidor.com/webhook --webhook-secret meu_segredo
```

## Opcoes do CLI

| Flag | Descricao |
|------|-----------|
| `file` | Caminho do arquivo de video/audio local |
| `--url` | URL publica do arquivo (alternativa ao arquivo local) |
| `--api-key` | Chave da API Murf Dub (ou use `MURFDUB_API_KEY` env var) |
| `--priority` | Prioridade do job: `LOW`, `NORMAL`, `HIGH` (padrao: `LOW`) |
| `--output`, `-o` | Diretorio de saida dos arquivos dublados (padrao: `./output`) |
| `--name` | Nome customizado para o arquivo |
| `--no-wait` | Nao esperar conclusao; apenas criar o job e sair |
| `--status JOB_ID` | Verificar status de um job existente (e baixar se completo) |
| `--webhook-url` | URL do webhook para notificacao de conclusao |
| `--webhook-secret` | Segredo para validacao HMAC do webhook |

## Como funciona

1. O script envia o video para a API do Murf Dub com target locale `pt_BR`
2. A API processa o audio: transcreve, traduz e sintetiza a voz em portugues brasileiro
3. O script faz polling do status ate a conclusao (ou timeout de 60 min)
4. Ao completar, baixa o video dublado e o arquivo de legendas (.srt) para o diretorio de saida

## Arquivos de saida

- `dubbed_pt_BR.mp4` - Video dublado em portugues brasileiro
- `dubbed_pt_BR.srt` - Legendas sincronizadas

## Notas importantes

- Os jobs expiram apos **72 horas** e nao podem ser editados via UI
- Formatos suportados: MP4, MP3, WAV, e outros formatos de video/audio comuns
- O video dublado mantem o video original, timestamps, musica de fundo e efeitos sonoros
- Creditos sao consumidos por minuto de audio processado

## Referencia da API

- [Documentacao Murf Dub API](https://murf.ai/api/docs/capabilities/dubbing)
- [Criar Job](https://murf.ai/api/docs/api-reference/dubbing/jobs/create)
- [Status do Job](https://murf.ai/api/docs/api-reference/dubbing/jobs/get-status)
- [Webhooks](https://murf.ai/api/docs/capabilities/dubbing/webhooks)
- [Idiomas disponiveis](https://murf.ai/api/docs/api-reference/dubbing/languages/list-destination-languages)
