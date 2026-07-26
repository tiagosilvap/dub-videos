# Dublar 3.0 — Dublagem de vídeos com sincronização avançada

Pipeline de dublagem de vídeos do inglês para português brasileiro, focado em **sincronização precisa** entre a fala traduzida e o conteúdo visual (código, slides, terminal) que o professor mostra na tela.

Usa inteligência artificial de ponta:
- **Whisper** (OpenAI) — transcrição com timestamps por palavra
- **GPT-4o-mini** — tradução contextual inteligente para cursos de programação
- **OpenAI TTS HD** — vozes naturais de alta qualidade
- **FFmpeg** — montagem de áudio por timeline absoluta

---

## Pré-requisitos

Antes de começar, você precisa ter instalado:

| Requisito | Como verificar | Como instalar |
|-----------|---------------|---------------|
| Python 3.10+ | `python3 --version` | [python.org](https://python.org) ou `brew install python` |
| FFmpeg | `ffmpeg -version` | `brew install ffmpeg` (Mac) |
| Conta OpenAI com créditos | - | [platform.openai.com](https://platform.openai.com) |

---

## Instalação passo a passo

### 1. Clonar/acessar o projeto

```bash
cd ~/projetos/Hotmart-Org/checkout/dub-videos-v3
```

### 2. Criar ambiente virtual Python

```bash
python3 -m venv venv
```

### 3. Ativar o ambiente virtual

```bash
source venv/bin/activate
```

> Você sabe que está ativado quando o terminal mostra `(venv)` no início da linha.

### 4. Instalar dependências

```bash
pip install -r requirements.txt
```

### 5. Configurar a API Key da OpenAI

Crie uma API key em https://platform.openai.com/api-keys e configure:

```bash
# Adicionar ao seu shell (zsh no Mac)
echo 'export OPENAI_API_KEY="sk-proj-..."' >> ~/.zshrc
source ~/.zshrc
```

Para bash:
```bash
echo 'export OPENAI_API_KEY="sk-proj-..."' >> ~/.bashrc
source ~/.bashrc
```

> A conta precisa ter créditos. Mínimo $5 dá pra ~8 vídeos de 30 min na qualidade máxima.

### 6. Verificar que tudo funciona

```bash
source venv/bin/activate
python3 dublar.py --help
```

Se aparecer o menu de ajuda, está tudo pronto.

---

## Como rodar

### Qualidade MÁXIMA (recomendado para estudo sério)

Este comando usa o máximo de potencial do projeto — melhor transcrição, melhor voz, melhor sincronização:

```bash
python3 dublar.py ~/Downloads/aula.mov \
  --modelo medium \
  --voz onyx \
  --tts-modelo tts-1-hd \
  --pausa-min 0.6 \
  --sim
```

**O que cada flag faz:**
- `--modelo medium` — Whisper medium: transcrição muito precisa (mais lento, mas erra menos)
- `--voz onyx` — Voz masculina grave e profissional (ótima pra cursos técnicos)
- `--tts-modelo tts-1-hd` — Voz em alta definição (som mais natural e humano)
- `--pausa-min 0.6` — Detecta pausas curtas do professor (melhor sincronização)
- `--sim` — Pula a confirmação de custo e roda direto

**Custo estimado:** ~$0.65 por vídeo de 30 min

---

### Uso PADRÃO (bom equilíbrio custo x qualidade)

```bash
python3 dublar.py ~/Downloads/aula.mov --voz onyx --sim
```

Usa os padrões do projeto:
- Whisper `small` (rápido e preciso pra maioria dos vídeos)
- TTS `tts-1-hd` (voz HD)
- Segmentação automática por pausas naturais

**Custo estimado:** ~$0.60 por vídeo de 30 min

---

### Modo ECONÔMICO (boa qualidade, metade do preço)

```bash
python3 dublar.py ~/Downloads/aula.mov --tts-modelo tts-1 --sim
```

Usa o modelo de voz mais barato. A qualidade ainda é boa, só um pouco menos natural.

**Custo estimado:** ~$0.35 por vídeo de 30 min

---

### Só LEGENDAS (sem gerar áudio — quase de graça)

```bash
python3 dublar.py ~/Downloads/aula.mov --apenas-legendas --sim
```

Gera apenas o arquivo `.srt` com legendas em português. Útil pra:
- Assistir com legendas no VLC/IINA
- Revisar a tradução antes de gerar o áudio completo

**Custo estimado:** ~$0.05 por vídeo de 30 min (só tradução, sem TTS)

---

### Modo DEBUG (para investigar problemas de sincronização)

```bash
python3 dublar.py ~/Downloads/aula.mov --debug --manter-temp --sim
```

Gera um arquivo `aula_debug.json` com todos os dados intermediários:
- Timestamp de início e fim de cada segmento
- Texto original em inglês
- Tradução em português
- Duração disponível
- Pausa detectada após cada segmento

Também mantém todos os arquivos temporários (áudios individuais, WAVs, etc.) para inspeção.

---

## Todas as flags disponíveis

| Flag | Valor padrão | O que faz |
|------|-------------|-----------|
| `--modelo` | `small` | Modelo Whisper para transcrição. Opções: `tiny`, `base`, `small`, `medium`, `large` |
| `--voz` | `onyx` | Voz do TTS. Opções: `alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer` |
| `--tts-modelo` | `tts-1-hd` | Modelo de voz. `tts-1` (rápido/barato) ou `tts-1-hd` (HD/caro) |
| `--pausa-min` | `0.8` | Pausa mínima em segundos para quebrar um segmento |
| `--seg-max` | `15` | Duração máxima de um segmento em segundos |
| `--apenas-legendas` | desativado | Gera só o arquivo .srt, sem dublar o vídeo |
| `--manter-temp` | desativado | Mantém os arquivos temporários no disco |
| `--sim` | desativado | Pula a pergunta "Continuar? [S/n]" |
| `--debug` | desativado | Salva JSON com todos os dados intermediários |

---

## Combinações de flags por cenário

### Aula onde o professor faz MUITAS pausas pra digitar código

```bash
python3 dublar.py ~/Downloads/aula.mov \
  --pausa-min 0.5 \
  --seg-max 12 \
  --sim
```

Detecta pausas mais curtas (0.5s) e limita segmentos a 12s. Resultado: a fala traduzida acompanha melhor cada bloco de explicação + código.

---

### Aula com fala CONTÍNUA (professor fala sem parar)

```bash
python3 dublar.py ~/Downloads/aula.mov \
  --pausa-min 1.2 \
  --seg-max 20 \
  --sim
```

Exige pausas maiores (1.2s) pra quebrar e permite segmentos de até 20s. Resultado: menos fragmentação, voz mais fluida.

---

### Áudio difícil de entender (sotaque forte, ruído)

```bash
python3 dublar.py ~/Downloads/aula.mov \
  --modelo medium \
  --sim
```

O modelo `medium` do Whisper é muito mais robusto com áudio difícil. É mais lento, mas erra menos.

---

### Voz feminina (preferência pessoal)

```bash
python3 dublar.py ~/Downloads/aula.mov \
  --voz nova \
  --sim
```

---

### Vídeo longo (1h+) com economia

```bash
python3 dublar.py ~/Downloads/aula_longa.mov \
  --tts-modelo tts-1 \
  --modelo small \
  --sim
```

---

### Testar tradução antes de gastar com TTS

```bash
# 1. Gera só legendas (barato)
python3 dublar.py ~/Downloads/aula.mov --apenas-legendas --sim

# 2. Abre o .srt pra conferir a tradução
cat ~/Downloads/aula_pt-br.srt

# 3. Se a tradução tá boa, gera o vídeo completo
python3 dublar.py ~/Downloads/aula.mov --sim
```

---

## Modelos Whisper (transcrição)

| Modelo | Velocidade | Qualidade | Uso recomendado |
|--------|-----------|-----------|-----------------|
| `tiny` | Muito rápido | Razoável | Testes rápidos |
| `base` | Rápido | Boa | Áudio limpo e claro |
| `small` | Médio | Muito boa | **Uso diário (padrão)** |
| `medium` | Lento | Excelente | Áudio difícil, sotaque, ruído |
| `large` | Muito lento | Máxima | Quando precisa de 100% de acurácia |

> O modelo `small` é o melhor custo-benefício pra a maioria dos cursos de programação em inglês.

---

## Vozes OpenAI TTS

| Voz | Descrição | Melhor para |
|-----|-----------|-------------|
| `onyx` | Masculina, grave, profissional | **Cursos técnicos (padrão)** |
| `nova` | Feminina, clara, amigável | Cursos didáticos |
| `echo` | Masculina, suave | Alternativa ao onyx |
| `alloy` | Neutra, equilibrada | Versátil |
| `fable` | Narradora, expressiva | Tutoriais narrativos |
| `shimmer` | Feminina, calorosa | Soft skills |

> Recomendo testar `onyx` e `nova` pra ver qual você prefere.

---

## Custo por cenário

| Cenário | Modelo TTS | Custo ~30 min | Custo ~1h |
|---------|-----------|---------------|-----------|
| Qualidade máxima | tts-1-hd + medium | ~$0.70 | ~$1.40 |
| Padrão | tts-1-hd + small | ~$0.60 | ~$1.20 |
| Econômico | tts-1 + small | ~$0.35 | ~$0.70 |
| Só legendas | - | ~$0.05 | ~$0.10 |

> Whisper roda localmente na sua máquina — não tem custo. O custo é apenas da tradução (GPT-4o-mini) e da geração de voz (TTS).

---

## O que o projeto gera

Para um arquivo `aula.mov`, o resultado fica na mesma pasta:

```
~/Downloads/
├── aula.mov              ← vídeo original
├── aula_pt-br.mp4        ← vídeo dublado (gerado)
├── aula_pt-br.srt        ← legendas em português (gerado)
└── aula_debug.json       ← dados de debug (só com --debug)
```

---

## Formatos de vídeo suportados

**Entrada:** `.mov`, `.mp4`, `.mkv`, `.avi`, `.webm`, `.m4v`, `.flv`

**Saída:** `.mp4` (H.264 + AAC)

---

## Como funciona por dentro

```
┌─────────────────────────────────────────────────────────────┐
│  1. EXTRAIR ÁUDIO                                           │
│     FFmpeg extrai áudio WAV mono 16kHz do vídeo             │
├─────────────────────────────────────────────────────────────┤
│  2. TRANSCREVER (Whisper, word_timestamps=True)             │
│     Cada PALAVRA recebe timestamp de início e fim           │
│     "So [0.2-0.4] we're [0.4-0.6] going [0.6-0.8]..."     │
├─────────────────────────────────────────────────────────────┤
│  3. SEGMENTAR POR PAUSAS NATURAIS                           │
│     Detecta quando o professor para de falar:               │
│     - Pausa >= 0.8s → quebra de segmento                   │
│     - Final de frase (. ! ?) com pausa → quebra            │
│     - Segmento > 15s → força quebra                        │
├─────────────────────────────────────────────────────────────┤
│  4. TRADUZIR (GPT-4o-mini, duration-aware)                  │
│     Informa o tempo disponível pro modelo:                  │
│     "[1] (3.2s) So we're going to create a component"      │
│     Se o tempo é curto, pede CONCISÃO na tradução           │
├─────────────────────────────────────────────────────────────┤
│  5. GERAR VOZ (OpenAI TTS HD)                               │
│     Cada segmento traduzido vira áudio MP3                  │
│     Velocidade ajustada pra caber no tempo (0.85x–1.35x)   │
│     Se ainda não cabe → trunca o áudio                     │
├─────────────────────────────────────────────────────────────┤
│  6. MONTAR TIMELINE ABSOLUTA (FFmpeg adelay + amix)         │
│     Cada áudio é posicionado no timestamp EXATO             │
│     Segmento 1 em 0.2s, segmento 2 em 4.5s, etc.          │
│     → Independente: erro em um NÃO atrasa os próximos      │
├─────────────────────────────────────────────────────────────┤
│  7. COMBINAR VÍDEO + ÁUDIO                                  │
│     Vídeo original (imagem) + áudio novo (dublagem)         │
│     Resultado: video_pt-br.mp4                              │
└─────────────────────────────────────────────────────────────┘
```

---

## Diferenças da V2 para a V3

| Aspecto | V2 | V3 |
|---------|----|----|
| Timestamps | Por segmento (~5-30s) | Por palavra (~0.3s) |
| Segmentação | `--agrupar 30` (fixa, cega) | Automática por pausas naturais |
| Tradução | Sem noção de tempo | Sabe quanto tempo tem disponível |
| Sincronização | Ajusta velocidade do bloco inteiro | Ajusta cada segmento individualmente |
| Se áudio passa do tempo | Vaza pro próximo segmento | Trunca (corta) para não atrasar |
| Montagem | Concatena sequencialmente | Posiciona cada áudio no timestamp exato |
| Velocidade máx | 1.5x (muito rápido, artificial) | 1.35x (mais natural) |
| TTS padrão | tts-1 (ok) | tts-1-hd (muito melhor) |
| Prompt de tradução | Básico | Otimizado pra oralidade brasileira |

**Resultado prático:** a fala traduzida acompanha o que o professor está mostrando/digitando na tela.

---

## Troubleshooting

### Áudio cortado no final de frases
Aumente a duração máxima por segmento:
```bash
python3 dublar.py video.mov --seg-max 20 --sim
```

### Fala muito rápida em alguns trechos
Isso acontece quando a tradução é mais longa que o original. O sistema acelera até 1.35x.
Para amenizar, use segmentos maiores (mais tempo disponível):
```bash
python3 dublar.py video.mov --pausa-min 1.0 --seg-max 20 --sim
```

### Dessincronização em trecho específico
Use o modo debug pra investigar:
```bash
python3 dublar.py video.mov --debug --manter-temp --sim
```
Abra o `_debug.json` e procure segmentos com `gap_after: 0` (sem pausa detectada).

### Transcrição com erros (palavras erradas)
Use um modelo Whisper mais preciso:
```bash
python3 dublar.py video.mov --modelo medium --sim
```

### "OPENAI_API_KEY não configurada"
Verifique que a variável está definida:
```bash
echo $OPENAI_API_KEY
```
Se não aparecer nada, configure novamente (veja seção Instalação).

### "FFmpeg não encontrado"
Instale via Homebrew:
```bash
brew install ffmpeg
```

### Processo muito lento
- O Whisper roda localmente — modelos maiores são mais lentos
- Use `--modelo small` (padrão) pra maioria dos vídeos
- O TTS é rápido (API da OpenAI)
- A montagem depende da quantidade de segmentos

---

## Dica: automatizar múltiplos vídeos

```bash
# Dublar todos os .mov de uma pasta
for video in ~/Downloads/curso/*.mov; do
  python3 dublar.py "$video" --sim
done
```

---

## Resumo rápido

```bash
# Setup (uma vez)
cd dub-videos-v3
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY="sk-proj-..."

# Uso diário
source venv/bin/activate
python3 dublar.py ~/Downloads/aula.mov --sim
```
