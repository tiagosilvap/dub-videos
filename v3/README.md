# Tech Video Dubbing

Ferramenta CLI para dublagem automatizada de vídeos técnicos do inglês para português brasileiro (EN → pt-BR). O pipeline completo transcreve o áudio original, traduz com contexto técnico, sintetiza voz em português e remonta o vídeo com áudio dublado e legendas embutidas.

## Funcionalidades

- **Transcrição** — Whisper (OpenAI) para speech-to-text do áudio original em inglês
- **Tradução** — GPT-4o com contexto de segmentos adjacentes para manter coerência técnica
- **Síntese de voz** — ElevenLabs (multilingual v2) com opção de voz masculina ou feminina
- **Separação de áudio** — Demucs (htdemucs) para isolar voz do background (música, efeitos)
- **Motor de sincronização** — ajusta timing da fala traduzida para alinhar com o vídeo original
- **Geração de legendas** — SRT embutido no MP4 ou exportado separadamente
- **Estimativa de custo** — exibe custos estimados antes e reais depois do processamento

## Instalação

```bash
pip install -e ".[dev]"
```

### Dependências adicionais

O Demucs (separação de áudio) precisa ser instalado separadamente por depender do PyTorch:

```bash
pip install demucs torch torchaudio
```

### FFmpeg

FFmpeg é obrigatório para manipulação de áudio/vídeo. Instale via:

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

## Configuração

### 1. Criar o arquivo de configuração

```bash
cp config.example.yaml config.yaml
```

### 2. Variáveis de ambiente

Defina as API keys como variáveis de ambiente:

| Variável | Serviço | Obrigatória |
|----------|---------|-------------|
| `OPENAI_API_KEY` | Whisper (transcrição) + GPT-4o (tradução) | Sim |
| `ELEVENLABS_API_KEY` | Síntese de voz | Sim (exceto modo `--apenas-legendas`) |

O `config.yaml` referencia essas variáveis via `${OPENAI_API_KEY}` e `${ELEVENLABS_API_KEY}`.

### 3. Personalizar config.yaml

O arquivo `config.example.yaml` documenta todas as opções disponíveis: parâmetros de pipeline, vozes, modelo de sincronização, formato de saída, custos e retry.

## Uso

```bash
dubbing <INPUT_FILE> [OPTIONS]
```

### Opções

| Opção | Descrição |
|-------|-----------|
| `--output / -o` | Diretório de saída (padrão: mesmo diretório do arquivo de entrada) |
| `--voz` | Gênero da voz: `masculina` ou `feminina` (padrão: `masculina`) |
| `--apenas-legendas` | Gera apenas o arquivo SRT, sem dublagem de áudio |
| `--debug` | Habilita saída JSON de debug com dados intermediários |
| `--manter-temp` | Preserva arquivos temporários após o processamento |
| `--config` | Caminho para arquivo de configuração customizado |
| `--help` | Exibe ajuda com todas as opções |

## Exemplos

### Dublagem básica com voz masculina

```bash
dubbing video_aula.mp4
```

### Voz feminina com diretório de saída específico

```bash
dubbing video_aula.mp4 --voz feminina --output ./dublado/
```

### Apenas legendas (gera arquivo .srt)

```bash
dubbing video_aula.mp4 --apenas-legendas --output ./legendas/
```

### Manter arquivos temporários para debugging

```bash
dubbing video_aula.mp4 --manter-temp --debug
```

### Usar arquivo de configuração customizado

```bash
dubbing video_aula.mp4 --config ./meu_config.yaml
```

## Arquivos de saída

### Modo completo (padrão)

```
output/
└── video_aula_pt-BR.mp4    # Vídeo com áudio dublado + trilha de legenda SRT embutida
```

### Modo apenas legendas (`--apenas-legendas`)

```
output/
└── video_aula_pt-BR.srt    # Arquivo de legendas SRT
```

### Com `--debug`

```
output/
├── video_aula_pt-BR.mp4
└── video_aula_debug.json    # Dados intermediários de cada etapa do pipeline
```

### Com `--manter-temp`

```
output/
├── video_aula_pt-BR.mp4
└── temp/
    ├── vocals.wav           # Áudio vocal isolado (Demucs)
    ├── background.wav       # Áudio de fundo isolado
    ├── transcription.json   # Transcrição Whisper com timestamps
    ├── translation.json     # Segmentos traduzidos
    └── segments/            # Áudios sintetizados por segmento
        ├── 001.mp3
        ├── 002.mp3
        └── ...
```

## Extração de legendas

O MP4 gerado contém uma trilha de legendas SRT embutida. Para extrair separadamente:

```bash
ffmpeg -i output/video_aula_pt-BR.mp4 -map 0:s:0 output/video_aula_pt-BR.srt
```

## Estimativa de custos

A ferramenta exibe uma estimativa de custo antes de iniciar o processamento e um relatório de custo real ao final. Custos são calculados com base na duração do vídeo, tokens de tradução e caracteres sintetizados.

Quando a estimativa ultrapassa R$ 10, um prompt de confirmação é exibido antes de prosseguir.

As taxas configuráveis estão no `config.yaml` na seção `costs` (Whisper por minuto, GPT-4o por 1k tokens, ElevenLabs por 1k caracteres, câmbio USD→BRL).

## Checkpoint e Resumo

A ferramenta salva progresso automaticamente a cada etapa concluída do pipeline. Se o processamento for interrompido (erro de rede, timeout de API, Ctrl+C), basta re-executar o mesmo comando — o pipeline retoma do último checkpoint completado sem reprocessar etapas anteriores.

## Formatos suportados

| Formato | Extensão |
|---------|----------|
| MP4 | `.mp4` |
| MKV | `.mkv` |
| AVI | `.avi` |
| MOV | `.mov` |
| WebM | `.webm` |

## Desenvolvimento

```bash
# Instalar com dependências de desenvolvimento
pip install -e ".[dev]"

# Rodar todos os testes
pytest

# Rodar apenas testes property-based
pytest -m property

# Rodar linter
ruff check src/ tests/

# Formatar código
ruff format src/ tests/
```

### Requisitos

- Python >= 3.11
- FFmpeg instalado no PATH
- Demucs + PyTorch (para separação de áudio)
