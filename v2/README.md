# Dublar 2.0 — Dublagem premium de vídeos com IA

Pipeline de dublagem EN → PT-BR de alta qualidade para vídeos técnicos de programação:

- **Whisper** (local) — transcrição precisa com timestamps
- **GPT-4o-mini** — tradução contextual que entende código
- **OpenAI TTS** — vozes naturais de alta qualidade
- **Sincronização absoluta** — cada trecho é posicionado no timestamp exato do original

---

## Setup

### Pré-requisitos

- macOS com Apple Silicon (M1/M2/M3/M4)
- Python 3.10+
- FFmpeg

### 1. Instalar FFmpeg

```bash
brew install ffmpeg
```

### 2. Criar ambiente Python

```bash
cd dub-videos

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Configurar API Key da OpenAI

1. Crie conta em https://platform.openai.com
2. Gere uma API key em https://platform.openai.com/api-keys
3. Adicione créditos (mínimo $5 — dura ~14 vídeos de 30 min)
4. Configure:

```bash
echo 'export OPENAI_API_KEY="sk-..."' >> ~/.zshrc
source ~/.zshrc
```

### 4. Verificar

```bash
source venv/bin/activate
python3 dublar.py --help
```

---

## Como usar

Sempre ative o venv antes de rodar:

```bash
cd dub-videos
source venv/bin/activate
```

### Comando recomendado (cursos de programação)

```bash
python3 dublar.py ~/Downloads/aula.mov --modelo small --agrupar 30 --sim
```

Este comando oferece o melhor equilíbrio entre qualidade de transcrição, contexto de tradução e sincronização.

---

## Receitas por objetivo

### Melhor sincronização com o vídeo

Use `--agrupar` com valores menores. Segmentos menores resultam em posicionamento mais preciso:

```bash
# Sincronização mais precisa (segmentos curtos)
python3 dublar.py video.mov --modelo small --agrupar 15

# Sem agrupamento — segmento por segmento do Whisper (máxima precisão temporal)
python3 dublar.py video.mov --modelo small
```

### Melhor contexto e fluidez na tradução

Blocos maiores dão ao GPT mais contexto e ao TTS frases mais longas (entonação natural):

```bash
# Blocos de 30s (recomendado — bom equilíbrio)
python3 dublar.py video.mov --modelo small --agrupar 30

# Blocos de 60s (máxima fluidez, tradução mais coesa)
python3 dublar.py video.mov --modelo small --agrupar 60
```

### Melhor qualidade de transcrição

Para vídeos com áudio difícil (sotaque forte, ruído de fundo):

```bash
python3 dublar.py video.mov --modelo medium --agrupar 30
```

### Qualidade máxima de voz (HD)

Custa o dobro em TTS, mas produz voz com mais nuances:

```bash
python3 dublar.py video.mov --modelo small --agrupar 30 --tts-modelo tts-1-hd
```

### Apenas legendas (sem áudio)

Gera só o `.srt` — útil para revisar tradução sem gastar com TTS:

```bash
python3 dublar.py video.mov --modelo small --agrupar 30 --apenas-legendas
```

### Depurar sincronização

Mantém os arquivos temporários para inspeção manual:

```bash
python3 dublar.py video.mov --modelo small --agrupar 30 --manter-temp --sim
```

Os arquivos temporários incluem cada segmento de áudio individual e suas versões ajustadas em velocidade/truncadas, permitindo verificar onde há problemas.

---

## Opções

| Flag | Padrão | Descrição |
|------|--------|-----------|
| `--modelo` | `base` | Modelo Whisper: tiny, base, small, medium, large |
| `--voz` | `onyx` | Voz OpenAI: alloy, echo, fable, onyx, nova, shimmer |
| `--tts-modelo` | `tts-1` | tts-1 (rápido, $15/1M chars) ou tts-1-hd (HD, $30/1M chars) |
| `--agrupar` | desativado | Agrupar segmentos em blocos de N segundos |
| `--apenas-legendas` | - | Só gera .srt, sem dublar |
| `--manter-temp` | - | Mantém arquivos temporários para debug |
| `--sim` | - | Pula confirmação de custo |

### Vozes OpenAI

| Voz | Descrição |
|-----|-----------|
| `onyx` | Masculina, grave, profissional (padrão) |
| `nova` | Feminina, clara, amigável |
| `alloy` | Neutra, equilibrada |
| `echo` | Masculina, suave |
| `fable` | Narradora, expressiva |
| `shimmer` | Feminina, calorosa |

### Modelos Whisper

| Modelo | Velocidade | Qualidade | Quando usar |
|--------|-----------|-----------|-------------|
| base | Rápido | Boa | Testes rápidos |
| small | Médio | Muito boa | **Uso diário** |
| medium | Lento | Excelente | Áudio difícil ou sotaque forte |

---

## Como funciona a sincronização

O pipeline garante que a narração acompanha o conteúdo visual:

1. **Whisper** transcreve com timestamps precisos de início/fim para cada segmento
2. **TTS** gera o áudio em português para cada segmento
3. **Ajuste de velocidade** acelera/desacelera o áudio (0.75x–1.5x) para caber na janela temporal original
4. **Truncamento** corta qualquer excedente que ainda ultrapasse o limite (evita sangramento)
5. **Posicionamento absoluto** coloca cada segmento no seu timestamp exato usando FFmpeg `adelay` — sem drift cumulativo

Cada segmento é posicionado **independentemente**. Um erro em um segmento não afeta os seguintes.

---

## Output

Para `aula01.mov`:
- `aula01_pt-br.mp4` — vídeo dublado com áudio sincronizado
- `aula01_pt-br.srt` — legendas em português

---

## Custo estimado

| Componente | Por vídeo de 30 min | Por 10 vídeos/mês |
|---|---|---|
| Whisper (local) | $0 | $0 |
| GPT-4o-mini (tradução) | ~$0.05 | ~$0.50 |
| OpenAI TTS (voz) | ~$0.30 | ~$3.00 |
| **Total** | **~$0.35** | **~$3.50** |

O script mostra o custo estimado antes de prosseguir. Use `--sim` para pular a confirmação.

---

## Formatos suportados

Entrada: `.mov`, `.mp4`, `.mkv`, `.avi`, `.webm`
Saída: `.mp4` (H.264 + AAC)
