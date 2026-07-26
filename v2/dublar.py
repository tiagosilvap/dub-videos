#!/usr/bin/env python3
"""
Dublar 3.0 — Pipeline avançado de dublagem de vídeos EN → PT-BR

Melhorias sobre a v2:
- Word-level timestamps do Whisper para granularidade máxima
- Segmentação inteligente por pausas naturais (detecta silêncio)
- Tradução com consciência de duração (pede concisão quando necessário)
- TTS com ajuste de velocidade por sentença individual
- Montagem por timeline absoluta (cada áudio posicionado no timestamp exato)
- Fallback: trunca áudio que excede a janela temporal

Uso:
    python3 dublar.py video.mov
    python3 dublar.py video.mp4 --modelo small --voz onyx --sim
    python3 dublar.py video.mp4 --apenas-legendas
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import whisper
except ImportError:
    print("❌ Whisper não instalado. Execute: pip install openai-whisper")
    sys.exit(1)

try:
    from openai import OpenAI
except ImportError:
    print("❌ OpenAI não instalado. Execute: pip install openai")
    sys.exit(1)

try:
    import pysrt
except ImportError:
    print("❌ pysrt não instalado. Execute: pip install pysrt")
    sys.exit(1)


# ============================================================
# Configuração
# ============================================================

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# Voz OpenAI TTS — opções: alloy, echo, fable, onyx, nova, shimmer
OPENAI_TTS_VOICE = "onyx"
OPENAI_TTS_MODEL = "tts-1-hd"  # v3 usa HD por padrão para melhor qualidade

# Modelo de tradução
TRANSLATION_MODEL = "gpt-4o-mini"

# Configurações de segmentação
MIN_PAUSE_GAP = 0.8       # Pausa mínima (em segundos) para considerar separação de bloco
MAX_SEGMENT_DURATION = 15  # Duração máxima de um segmento traduzível (segundos)
MIN_SEGMENT_DURATION = 1.5 # Duração mínima de um segmento (evita fragmentos)

# Limites de ajuste de velocidade
MIN_SPEED = 0.85   # Mínimo: 85% da velocidade (desacelerar pouco)
MAX_SPEED = 1.35   # Máximo: 135% da velocidade (acelerar moderado)


# System prompt para tradução contextual de cursos técnicos
TRANSLATION_SYSTEM_PROMPT = """Você é um tradutor especializado em cursos de programação e tecnologia.
Seu objetivo é traduzir de forma natural, como um professor brasileiro falaria.

Regras:
1. Traduza de inglês para português do Brasil de forma natural e fluida.
2. Mantenha termos técnicos em inglês quando são usados assim no Brasil:
   - Nomes de linguagens/frameworks: React, JavaScript, TypeScript, Python, Vue, Angular, Node.js
   - Conceitos de programação: array, string, boolean, callback, promise, async, await, middleware, deploy, commit, push, pull, merge, branch, hook, state, props, component, render, endpoint, request, response, payload, token, hash, buffer, stream, socket, thread, mutex, semaphore
   - Ferramentas: npm, yarn, webpack, Docker, Git, GitHub, VS Code, terminal, Kubernetes, Redis, MongoDB
   - Siglas: API, REST, GraphQL, HTTP, JSON, CSS, HTML, DOM, SQL, CLI, SDK, CDN, CI/CD, ORM, CRUD
3. Traduza como se fosse um professor brasileiro explicando — use linguagem acessível e coloquial.
4. Não adicione explicações extras. Traduza fielmente o conteúdo original.
5. Mantenha a mesma estrutura e ordem das frases.
6. Nunca traduza nomes de funções, variáveis, ou código-fonte mencionados na fala.
7. Use "a gente" em vez de "nós" quando soar mais natural.
8. Para "we're going to" → "vamos"; "let's" → "vamos"; "I'm going to" → "eu vou".
9. IMPORTANTE: Quando indicado que o tempo é limitado, seja CONCISO. Prefira frases curtas.
   Exemplo: "So what we're going to do now is" → "Agora vamos" (não "Então o que a gente vai fazer agora é")
10. Contrações e oralidade: use "pra" em vez de "para", "tá" em vez de "está" quando apropriado.
"""


# ============================================================
# Utilitários
# ============================================================

def verificar_dependencias():
    """Verifica se FFmpeg está instalado."""
    if not shutil.which("ffmpeg"):
        print("❌ FFmpeg não encontrado! Instale com: brew install ffmpeg")
        sys.exit(1)
    if not shutil.which("ffprobe"):
        print("❌ ffprobe não encontrado! Instale com: brew install ffmpeg")
        sys.exit(1)


def obter_duracao_media(path: str) -> float:
    """Retorna a duração de um arquivo de mídia em segundos."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-show_entries", "format=duration",
        "-of", "json", str(path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return 0.0
    data = json.loads(result.stdout)
    return float(data.get("format", {}).get("duration", 0))


def formatar_tempo(segundos: float) -> str:
    """Formata segundos em HH:MM:SS."""
    h = int(segundos // 3600)
    m = int((segundos % 3600) // 60)
    s = int(segundos % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# ============================================================
# Etapa 1: Extrair áudio do vídeo
# ============================================================

def extrair_audio(video_path: Path, output_path: Path) -> Path:
    """Extrai o áudio do vídeo como WAV mono 16kHz."""
    print(f"\n🎵 Extraindo áudio de: {video_path.name}")

    audio_path = output_path / "audio.wav"
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", "16000", "-ac", "1",
        str(audio_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ Erro ao extrair áudio: {result.stderr}")
        sys.exit(1)

    print(f"   ✅ Áudio extraído")
    return audio_path


# ============================================================
# Etapa 2: Transcrever com Whisper (word-level timestamps)
# ============================================================

def transcrever(audio_path: Path, modelo: str) -> dict:
    """
    Transcreve o áudio usando Whisper com word-level timestamps.
    Retorna o resultado completo do Whisper com timestamps por palavra.
    """
    print(f"\n📝 Transcrevendo com Whisper (modelo: {modelo}, word timestamps: ON)...")
    print("   Isso pode levar alguns minutos...")

    model = whisper.load_model(modelo)
    result = model.transcribe(
        str(audio_path),
        language="en",
        verbose=False,
        word_timestamps=True,  # v3: timestamps por palavra!
    )

    total_segs = len(result["segments"])
    duracao = result["segments"][-1]["end"] if result["segments"] else 0
    total_words = sum(
        len(seg.get("words", []))
        for seg in result["segments"]
    )
    print(f"   ✅ Transcrição: {total_segs} segmentos, {total_words} palavras, {duracao:.1f}s")
    return result


# ============================================================
# Etapa 3: Segmentação inteligente por pausas naturais
# ============================================================

def segmentar_por_pausas(whisper_result: dict) -> list[dict]:
    """
    Cria segmentos baseados em pausas naturais do falante.
    
    Estratégia:
    1. Coleta todas as palavras com timestamps do Whisper
    2. Detecta gaps (pausas) entre palavras
    3. Agrupa palavras em sentenças respeitando:
       - Pausas naturais (>= MIN_PAUSE_GAP)
       - Duração máxima por segmento (MAX_SEGMENT_DURATION)
       - Duração mínima por segmento (MIN_SEGMENT_DURATION)
       - Pontuação (final de frase)
    """
    print(f"\n🔗 Segmentando por pausas naturais (gap >= {MIN_PAUSE_GAP}s)...")

    # Coletar todas as palavras com timestamps
    all_words = []
    for seg in whisper_result["segments"]:
        words = seg.get("words", [])
        if not words:
            # Fallback: se não tem word timestamps, usar o segmento inteiro
            all_words.append({
                "word": seg["text"].strip(),
                "start": seg["start"],
                "end": seg["end"],
            })
        else:
            for w in words:
                all_words.append({
                    "word": w["word"].strip(),
                    "start": w["start"],
                    "end": w["end"],
                })

    if not all_words:
        return []

    # Agrupar palavras em segmentos baseado em pausas e pontuação
    segmentos = []
    current_words = [all_words[0]]
    current_start = all_words[0]["start"]

    for i in range(1, len(all_words)):
        word = all_words[i]
        prev_word = all_words[i - 1]

        gap = word["start"] - prev_word["end"]
        current_duration = prev_word["end"] - current_start
        text_so_far = " ".join(w["word"] for w in current_words)

        # Decidir se deve quebrar aqui
        should_break = False

        # Regra 1: Pausa natural longa (professor parou pra digitar/mostrar algo)
        if gap >= MIN_PAUSE_GAP and current_duration >= MIN_SEGMENT_DURATION:
            should_break = True

        # Regra 2: Segmento atingiu duração máxima
        elif current_duration >= MAX_SEGMENT_DURATION:
            # Quebrar no último ponto/vírgula/? encontrado
            should_break = True

        # Regra 3: Final de frase (ponto, !, ?) com duração razoável
        elif current_duration >= MIN_SEGMENT_DURATION:
            last_char = text_so_far.rstrip()[-1] if text_so_far.strip() else ""
            if last_char in ".!?" and gap >= 0.3:
                should_break = True

        if should_break:
            # Finalizar segmento atual
            segmentos.append({
                "start": current_start,
                "end": prev_word["end"],
                "text": " ".join(w["word"] for w in current_words).strip(),
                "gap_after": gap,  # pausa depois deste segmento
            })
            current_words = [word]
            current_start = word["start"]
        else:
            current_words.append(word)

    # Último segmento
    if current_words:
        segmentos.append({
            "start": current_start,
            "end": current_words[-1]["end"],
            "text": " ".join(w["word"] for w in current_words).strip(),
            "gap_after": 0,
        })

    # Atribuir IDs
    for i, seg in enumerate(segmentos):
        seg["id"] = i

    # Estatísticas
    duracoes = [s["end"] - s["start"] for s in segmentos]
    gaps = [s["gap_after"] for s in segmentos if s["gap_after"] > 0]
    print(f"   ✅ {len(segmentos)} segmentos criados")
    print(f"      Duração média: {sum(duracoes)/len(duracoes):.1f}s"
          f" (min: {min(duracoes):.1f}s, max: {max(duracoes):.1f}s)")
    if gaps:
        print(f"      Pausas detectadas: {len(gaps)}"
              f" (média: {sum(gaps)/len(gaps):.1f}s)")

    return segmentos


# ============================================================
# Etapa 4: Traduzir com GPT-4o-mini (duration-aware)
# ============================================================

def traduzir(segmentos: list[dict], client: OpenAI) -> list[dict]:
    """
    Traduz segmentos usando GPT-4o-mini com consciência de duração.
    
    Quando um segmento tem pouco tempo disponível, instrui o modelo
    a ser mais conciso na tradução.
    """
    if not OPENAI_API_KEY:
        print("\n❌ OPENAI_API_KEY não configurada!")
        print("   export OPENAI_API_KEY='sk-...'")
        sys.exit(1)

    print(f"\n🌐 Traduzindo {len(segmentos)} segmentos com {TRANSLATION_MODEL}...")
    print("   (tradução com consciência de duração temporal)")

    segmentos_traduzidos = []
    BATCH_SIZE = 5

    for i in range(0, len(segmentos), BATCH_SIZE):
        batch = segmentos[i:i + BATCH_SIZE]

        # Montar texto com info de duração para cada segmento
        textos_numerados = []
        for j, seg in enumerate(batch):
            duracao = seg["end"] - seg["start"]
            # Estimar chars/segundo disponíveis
            # Português falado ~13-15 chars/segundo no TTS
            chars_disponiveis = int(duracao * 14)
            chars_original = len(seg["text"])

            # Se o texto original já é longo para o tempo, pedir concisão
            if chars_original > chars_disponiveis * 0.8:
                constraint = f" [CONCISO: máx ~{chars_disponiveis} caracteres]"
            else:
                constraint = ""

            textos_numerados.append(
                f"[{j+1}] ({duracao:.1f}s){constraint} {seg['text']}"
            )

        texto_para_traduzir = "\n".join(textos_numerados)

        user_prompt = f"""Traduza os seguintes segmentos de um curso de programação para português do Brasil.
Mantenha a numeração [1], [2], etc. O tempo disponível para cada fala está indicado em parênteses.
Quando marcado [CONCISO], a tradução DEVE ser mais curta — prefira frases diretas e corte palavras desnecessárias.

{texto_para_traduzir}"""

        try:
            response = client.chat.completions.create(
                model=TRANSLATION_MODEL,
                messages=[
                    {"role": "system", "content": TRANSLATION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
            )
            traducao_raw = response.choices[0].message.content
        except Exception as e:
            print(f"   ❌ Erro na tradução do batch {i//BATCH_SIZE}: {e}")
            # Fallback: usar texto original
            for seg in batch:
                segmentos_traduzidos.append({**seg, "text_en": seg["text"], "text_pt": seg["text"]})
            continue

        # Parsear resposta
        traducoes = _parsear_traducao(traducao_raw, len(batch))

        for j, seg in enumerate(batch):
            texto_pt = traducoes[j] if j < len(traducoes) else seg["text"]
            segmentos_traduzidos.append({
                **seg,
                "text_en": seg["text"],
                "text_pt": texto_pt,
            })

        progresso = min(i + BATCH_SIZE, len(segmentos))
        print(f"   Traduzido: {progresso}/{len(segmentos)}")

    print(f"   ✅ Tradução concluída")
    return segmentos_traduzidos


def _parsear_traducao(texto_raw: str, expected_count: int) -> list[str]:
    """Extrai segmentos traduzidos da resposta do GPT."""
    import re

    linhas = texto_raw.strip().split("\n")
    traducoes = []
    current_text = ""
    current_idx = -1

    for linha in linhas:
        match = re.match(r'^\[(\d+)\]\s*(.*)', linha)
        if match:
            if current_idx >= 0 and current_text:
                traducoes.append(current_text.strip())
            current_idx = int(match.group(1))
            current_text = match.group(2)
        else:
            if current_idx >= 0:
                current_text += " " + linha.strip()

    if current_idx >= 0 and current_text:
        traducoes.append(current_text.strip())

    if not traducoes:
        traducoes = [texto_raw.strip()]

    while len(traducoes) < expected_count:
        traducoes.append("")

    return traducoes


# ============================================================
# Etapa 5: Gerar áudio com OpenAI TTS (per-segment sync)
# ============================================================

def gerar_audio_tts(segmentos: list[dict], output_path: Path,
                    client: OpenAI, voice: str, model: str) -> list[dict]:
    """
    Gera áudio TTS para cada segmento e ajusta velocidade individualmente.
    
    Estratégia de sincronização:
    1. Gera áudio TTS para cada segmento
    2. Mede a duração real do áudio gerado
    3. Calcula o fator de ajuste necessário
    4. Se dentro dos limites (0.85x-1.35x): ajusta velocidade
    5. Se excede os limites: trunca o áudio para caber na janela
    """
    print(f"\n🔊 Gerando áudio com OpenAI TTS (voz: {voice}, modelo: {model})...")
    print(f"   Sincronização por segmento individual")

    tts_dir = output_path / "tts_segments"
    tts_dir.mkdir(exist_ok=True)

    segmentos_com_audio = []
    stats = {"ok": 0, "ajustado": 0, "truncado": 0, "erro": 0}

    for i, seg in enumerate(segmentos):
        if not seg.get("text_pt") or not seg["text_pt"].strip():
            stats["erro"] += 1
            continue

        audio_raw = tts_dir / f"seg_{i:04d}_raw.mp3"
        audio_final = tts_dir / f"seg_{i:04d}_final.mp3"

        # Gerar áudio TTS
        try:
            with client.audio.speech.with_streaming_response.create(
                model=model,
                voice=voice,
                input=seg["text_pt"],
                response_format="mp3",
            ) as response:
                response.stream_to_file(str(audio_raw))
        except Exception as e:
            print(f"   ⚠️  Erro no segmento {i}: {e}")
            stats["erro"] += 1
            continue

        # Medir duração real do áudio gerado
        duracao_tts = obter_duracao_media(str(audio_raw))
        duracao_disponivel = seg["end"] - seg["start"]

        if duracao_tts <= 0 or duracao_disponivel <= 0:
            stats["erro"] += 1
            continue

        # Calcular fator de ajuste
        fator = duracao_tts / duracao_disponivel

        if 0.95 <= fator <= 1.05:
            # Quase perfeito — não mexer
            shutil.copy2(str(audio_raw), str(audio_final))
            stats["ok"] += 1
        elif MIN_SPEED <= fator <= MAX_SPEED:
            # Ajustar velocidade (dentro dos limites aceitáveis)
            _ajustar_velocidade(str(audio_raw), str(audio_final), fator)
            stats["ajustado"] += 1
        else:
            # Fora dos limites — ajustar o máximo possível e truncar
            fator_clamped = max(MIN_SPEED, min(MAX_SPEED, fator))
            audio_ajustado = tts_dir / f"seg_{i:04d}_speed.mp3"
            _ajustar_velocidade(str(audio_raw), str(audio_ajustado), fator_clamped)

            # Truncar para caber na janela
            _truncar_audio(str(audio_ajustado), str(audio_final), duracao_disponivel)
            stats["truncado"] += 1

        segmentos_com_audio.append({
            **seg,
            "audio_file": str(audio_final),
            "duracao_tts": min(obter_duracao_media(str(audio_final)), duracao_disponivel),
        })

        if (i + 1) % 10 == 0:
            print(f"   Gerado: {i + 1}/{len(segmentos)}")

    print(f"   ✅ Áudio gerado: {len(segmentos_com_audio)} segmentos")
    print(f"      Perfeitos: {stats['ok']} | Ajustados: {stats['ajustado']}"
          f" | Truncados: {stats['truncado']} | Erros: {stats['erro']}")
    return segmentos_com_audio


def _ajustar_velocidade(input_file: str, output_file: str, fator: float):
    """Ajusta a velocidade do áudio usando atempo filter do FFmpeg."""
    # FFmpeg atempo aceita valores entre 0.5 e 100.0
    # Para fatores > 2.0 ou < 0.5, encadear múltiplos filtros atempo
    filtros = []
    f = fator
    while f > 2.0:
        filtros.append("atempo=2.0")
        f /= 2.0
    while f < 0.5:
        filtros.append("atempo=0.5")
        f *= 2.0
    filtros.append(f"atempo={f:.4f}")

    filtro_str = ",".join(filtros)

    cmd = [
        "ffmpeg", "-y", "-i", input_file,
        "-filter:a", filtro_str,
        "-vn", output_file
    ]
    subprocess.run(cmd, capture_output=True, text=True)


def _truncar_audio(input_file: str, output_file: str, duracao_max: float):
    """Trunca o áudio para não exceder a duração máxima."""
    cmd = [
        "ffmpeg", "-y", "-i", input_file,
        "-t", f"{duracao_max:.3f}",
        "-acodec", "copy",
        output_file
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # Fallback: copiar sem truncar
        shutil.copy2(input_file, output_file)


# ============================================================
# Etapa 6: Montagem por timeline absoluta
# ============================================================

def montar_audio_final(segmentos: list[dict], output_path: Path,
                       duracao_video: float) -> Path:
    """
    Monta o áudio final posicionando cada segmento no timestamp ABSOLUTO.
    
    Diferente da v2 (concat sequencial), a v3 usa amix com adelay para
    posicionar cada áudio exatamente no tempo correto da timeline.
    Isso garante que mesmo se um áudio anterior der problema, o próximo
    começa no momento certo.
    
    Para vídeos com muitos segmentos, divide em chunks para não exceder
    limites do FFmpeg.
    """
    print(f"\n🎬 Montando áudio final (timeline absoluta)...")

    if not segmentos:
        print("   ⚠️  Nenhum segmento de áudio para montar")
        silencio = output_path / "silencio.wav"
        _gerar_silencio(str(silencio), duracao_video)
        return silencio

    audio_final_path = output_path / "audio_final.wav"

    # Para muitos segmentos, usar abordagem em chunks
    CHUNK_SIZE = 30  # FFmpeg tem limite de inputs simultâneos

    if len(segmentos) <= CHUNK_SIZE:
        _montar_chunk(segmentos, str(audio_final_path), duracao_video, output_path)
    else:
        # Dividir em chunks, montar cada um, depois concatenar
        chunk_files = []
        chunks = [segmentos[i:i+CHUNK_SIZE] for i in range(0, len(segmentos), CHUNK_SIZE)]

        for idx, chunk in enumerate(chunks):
            chunk_start = chunk[0]["start"]
            chunk_end = min(chunk[-1]["end"] + chunk[-1].get("gap_after", 0), duracao_video)
            if idx < len(chunks) - 1:
                chunk_end = chunks[idx + 1][0]["start"]

            chunk_duration = chunk_end - chunk_start
            chunk_file = output_path / f"chunk_{idx:03d}.wav"

            # Ajustar timestamps relativos ao chunk
            chunk_relativo = []
            for seg in chunk:
                chunk_relativo.append({
                    **seg,
                    "start": seg["start"] - chunk_start,
                    "end": seg["end"] - chunk_start,
                })

            _montar_chunk(chunk_relativo, str(chunk_file), chunk_duration, output_path)
            chunk_files.append(chunk_file)

        # Concatenar chunks
        concat_list = output_path / "chunks_concat.txt"
        with open(concat_list, "w") as f:
            for cf in chunk_files:
                f.write(f"file '{cf}'\n")

        cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "1",
            str(audio_final_path)
        ]
        subprocess.run(cmd, capture_output=True, text=True)

    # Garantir que o áudio tem a mesma duração do vídeo
    duracao_audio = obter_duracao_media(str(audio_final_path))
    if duracao_audio < duracao_video - 0.5:
        audio_padded = output_path / "audio_final_padded.wav"
        pad = duracao_video - duracao_audio
        cmd = [
            "ffmpeg", "-y", "-i", str(audio_final_path),
            "-af", f"apad=pad_dur={pad}",
            "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "1",
            str(audio_padded)
        ]
        subprocess.run(cmd, capture_output=True, text=True)
        audio_final_path = audio_padded

    duracao_final = obter_duracao_media(str(audio_final_path))
    print(f"   ✅ Áudio final: {duracao_final:.1f}s (vídeo: {duracao_video:.1f}s)")
    return audio_final_path


def _montar_chunk(segmentos: list[dict], output_file: str,
                  duracao_total: float, work_dir: Path):
    """
    Monta um chunk de áudio posicionando segmentos via timeline absoluta.
    
    Usa a abordagem: gerar base de silêncio + overlay cada segmento
    no timestamp correto usando adelay + amix.
    """
    if not segmentos:
        _gerar_silencio(output_file, duracao_total)
        return

    # Gerar base de silêncio com a duração total
    silencio_base = work_dir / f"silence_base_{os.getpid()}_{id(segmentos)}.wav"
    _gerar_silencio(str(silencio_base), duracao_total)

    # Converter todos os segmentos para WAV 44100Hz mono
    wav_files = []
    for seg in segmentos:
        wav_file = work_dir / f"seg_wav_{seg['id']}_{os.getpid()}.wav"
        cmd = [
            "ffmpeg", "-y", "-i", seg["audio_file"],
            "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "1",
            str(wav_file)
        ]
        subprocess.run(cmd, capture_output=True, text=True)
        wav_files.append((str(wav_file), seg["start"]))

    # Construir filtro complexo com adelay para posicionar cada áudio
    inputs = ["-i", str(silencio_base)]
    filter_parts = []

    for idx, (wav_file, start_time) in enumerate(wav_files):
        inputs.extend(["-i", wav_file])
        delay_ms = int(start_time * 1000)
        # Input index é idx+1 (0 é o silêncio base)
        filter_parts.append(
            f"[{idx+1}]adelay={delay_ms}|{delay_ms},apad=whole_dur={duracao_total}[d{idx}]"
        )

    # Mix all: silêncio base + todos os segmentos com delay
    all_inputs = "[0]" + "".join(f"[d{idx}]" for idx in range(len(wav_files)))
    n_inputs = len(wav_files) + 1
    filter_parts.append(
        f"{all_inputs}amix=inputs={n_inputs}:duration=first:normalize=0[out]"
    )

    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "1",
        output_file
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        # Fallback: montagem sequencial simples
        print(f"   ⚠️  Fallback para montagem sequencial (chunk com {len(segmentos)} segs)")
        _montar_sequencial_fallback(segmentos, output_file, duracao_total, work_dir)


def _montar_sequencial_fallback(segmentos: list[dict], output_file: str,
                                 duracao_total: float, work_dir: Path):
    """Fallback: monta áudio sequencialmente (como v2) se timeline falhar."""
    concat_list = work_dir / f"concat_fallback_{os.getpid()}.txt"

    with open(concat_list, "w") as f:
        last_end = 0.0

        for seg in segmentos:
            gap = seg["start"] - last_end
            if gap > 0.01:
                silence_file = work_dir / f"sil_fb_{seg['id']}.wav"
                _gerar_silencio(str(silence_file), gap)
                f.write(f"file '{silence_file}'\n")

            seg_wav = work_dir / f"seg_fb_{seg['id']}.wav"
            cmd = [
                "ffmpeg", "-y", "-i", seg["audio_file"],
                "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "1",
                str(seg_wav)
            ]
            subprocess.run(cmd, capture_output=True, text=True)
            f.write(f"file '{seg_wav}'\n")

            duracao_seg = obter_duracao_media(str(seg_wav))
            last_end = seg["start"] + duracao_seg

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "1",
        output_file
    ]
    subprocess.run(cmd, capture_output=True, text=True)


def _gerar_silencio(output_file: str, duracao: float):
    """Gera arquivo de silêncio WAV."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=mono",
        "-t", f"{duracao:.3f}",
        "-acodec", "pcm_s16le",
        output_file
    ]
    subprocess.run(cmd, capture_output=True, text=True)


# ============================================================
# Etapa 7: Montar vídeo final
# ============================================================

def montar_video_final(video_path: Path, audio_path: Path, output_video: Path):
    """Combina o vídeo original com o novo áudio dublado."""
    print(f"\n📹 Montando vídeo final...")

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-c:v", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        str(output_video)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"   ❌ Erro ao montar vídeo: {result.stderr[:300]}")
        sys.exit(1)

    print(f"   ✅ Vídeo dublado salvo: {output_video}")


# ============================================================
# Etapa extra: Gerar legendas .srt
# ============================================================

def gerar_srt(segmentos: list[dict], output_srt: Path):
    """Gera arquivo de legendas .srt."""
    print(f"\n📄 Gerando legendas: {output_srt.name}")

    subs = pysrt.SubRipFile()

    for seg in segmentos:
        start_time = pysrt.SubRipTime(seconds=seg["start"])
        end_time = pysrt.SubRipTime(seconds=seg["end"])
        item = pysrt.SubRipItem(
            index=seg["id"] + 1,
            start=start_time,
            end=end_time,
            text=seg["text_pt"],
        )
        subs.append(item)

    subs.save(str(output_srt), encoding="utf-8")
    print(f"   ✅ Legendas salvas: {output_srt}")


# ============================================================
# Estimativa de custo
# ============================================================

def estimar_custo(segmentos: list[dict], tts_model: str) -> dict:
    """Estima o custo da tradução + TTS."""
    total_chars = sum(len(seg["text"]) for seg in segmentos)
    total_chars_pt_est = int(total_chars * 1.1)  # v3: tradução mais concisa (~10% maior)

    # GPT-4o-mini: ~$0.15/1M input tokens, ~$0.60/1M output tokens
    tokens_in = total_chars / 4
    tokens_out = total_chars_pt_est / 4
    custo_traducao = (tokens_in * 0.15 / 1_000_000) + (tokens_out * 0.60 / 1_000_000)

    # OpenAI TTS: $15/1M chars (tts-1) ou $30/1M chars (tts-1-hd)
    preco_tts = 30 if tts_model == "tts-1-hd" else 15
    custo_tts = total_chars_pt_est * preco_tts / 1_000_000

    return {
        "chars_en": total_chars,
        "chars_pt_est": total_chars_pt_est,
        "custo_traducao": custo_traducao,
        "custo_tts": custo_tts,
        "custo_total": custo_traducao + custo_tts,
    }


# ============================================================
# Pipeline principal
# ============================================================

def main():
    global MIN_PAUSE_GAP, MAX_SEGMENT_DURATION

    parser = argparse.ArgumentParser(
        description="Dublar 3.0 — Dublagem avançada com sincronização precisa EN → PT-BR"
    )
    parser.add_argument("video", help="Caminho do vídeo a ser dublado")
    parser.add_argument("--modelo", default="small",
                        help="Modelo Whisper: tiny, base, small, medium, large (padrão: small)")
    parser.add_argument("--voz", default=OPENAI_TTS_VOICE,
                        help=f"Voz OpenAI: alloy, echo, fable, onyx, nova, shimmer (padrão: {OPENAI_TTS_VOICE})")
    parser.add_argument("--tts-modelo", default=OPENAI_TTS_MODEL,
                        choices=["tts-1", "tts-1-hd"],
                        help=f"Modelo TTS: tts-1 (rápido) ou tts-1-hd (qualidade) (padrão: {OPENAI_TTS_MODEL})")
    parser.add_argument("--pausa-min", type=float, default=MIN_PAUSE_GAP,
                        help=f"Pausa mínima para quebra de segmento em segundos (padrão: {MIN_PAUSE_GAP})")
    parser.add_argument("--seg-max", type=float, default=MAX_SEGMENT_DURATION,
                        help=f"Duração máxima por segmento em segundos (padrão: {MAX_SEGMENT_DURATION})")
    parser.add_argument("--apenas-legendas", action="store_true",
                        help="Só gera legendas .srt, sem dublar")
    parser.add_argument("--manter-temp", action="store_true",
                        help="Mantém arquivos temporários para debug")
    parser.add_argument("--sim", action="store_true",
                        help="Pular confirmação de custo estimado")
    parser.add_argument("--debug", action="store_true",
                        help="Salva JSON intermediário com timestamps e traduções")

    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    if not video_path.exists():
        print(f"❌ Arquivo não encontrado: {video_path}")
        sys.exit(1)

    if not OPENAI_API_KEY:
        print("❌ OPENAI_API_KEY não configurada!")
        print("   export OPENAI_API_KEY='sk-...'")
        sys.exit(1)

    verificar_dependencias()

    # Atualizar configurações globais com args
    MIN_PAUSE_GAP = args.pausa_min
    MAX_SEGMENT_DURATION = args.seg_max

    # Inicializar cliente OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)

    # Paths de output
    stem = video_path.stem
    output_video = video_path.parent / f"{stem}_pt-br.mp4"
    output_srt = video_path.parent / f"{stem}_pt-br.srt"

    temp_dir = Path(tempfile.mkdtemp(prefix="dublar3_"))

    print("=" * 60)
    print("🎬 DUBLAR 3.0 — Dublagem com sincronização avançada")
    print("=" * 60)
    print(f"   Vídeo:        {video_path.name}")
    print(f"   Whisper:      {args.modelo} (word timestamps)")
    print(f"   Voz:          {args.voz} ({args.tts_modelo})")
    print(f"   Pausa mín:    {args.pausa_min}s")
    print(f"   Seg máximo:   {args.seg_max}s")
    print(f"   Montagem:     timeline absoluta (adelay)")
    print(f"   Temp:         {temp_dir}")
    print("=" * 60)

    try:
        # 1. Extrair áudio
        audio_path = extrair_audio(video_path, temp_dir)

        # 2. Transcrever com word timestamps
        whisper_result = transcrever(audio_path, args.modelo)

        if not whisper_result["segments"]:
            print("\n❌ Nenhum áudio detectado no vídeo.")
            sys.exit(1)

        # 3. Segmentar por pausas naturais
        segmentos = segmentar_por_pausas(whisper_result)

        if not segmentos:
            print("\n❌ Nenhum segmento criado.")
            sys.exit(1)

        # Estimar custo
        custo = estimar_custo(segmentos, args.tts_modelo)
        print(f"\n💰 Custo estimado:")
        print(f"   Tradução (GPT-4o-mini): ${custo['custo_traducao']:.4f}")
        print(f"   TTS ({args.tts_modelo}):          ${custo['custo_tts']:.4f}")
        print(f"   Total:                  ${custo['custo_total']:.4f}")

        if not args.sim and not args.apenas_legendas:
            resposta = input("\n   Continuar? [S/n] ").strip().lower()
            if resposta in ("n", "no", "nao", "não"):
                print("   Cancelado.")
                sys.exit(0)

        # 4. Traduzir (duration-aware)
        segmentos_traduzidos = traduzir(segmentos, client)

        # Debug: salvar JSON intermediário
        if args.debug:
            debug_file = video_path.parent / f"{stem}_debug.json"
            with open(debug_file, "w", encoding="utf-8") as f:
                json.dump(segmentos_traduzidos, f, ensure_ascii=False, indent=2)
            print(f"\n🐛 Debug salvo: {debug_file}")

        # 5. Gerar legendas .srt
        gerar_srt(segmentos_traduzidos, output_srt)

        # 6. Gerar áudio e montar vídeo
        if not args.apenas_legendas:
            segmentos_com_audio = gerar_audio_tts(
                segmentos_traduzidos, temp_dir, client,
                args.voz, args.tts_modelo
            )

            duracao_video = obter_duracao_media(str(video_path))
            audio_final = montar_audio_final(
                segmentos_com_audio, temp_dir, duracao_video
            )
            montar_video_final(video_path, audio_final, output_video)

        # Resumo
        print("\n" + "=" * 60)
        print("✅ CONCLUÍDO!")
        print("=" * 60)
        if not args.apenas_legendas:
            print(f"   🎬 Vídeo dublado: {output_video}")
        print(f"   📄 Legendas:      {output_srt}")
        print(f"   💰 Custo real:    ~${custo['custo_total']:.4f}")
        print(f"   📊 Segmentos:     {len(segmentos_traduzidos)}")
        print("=" * 60)

    finally:
        if not args.manter_temp:
            shutil.rmtree(temp_dir, ignore_errors=True)
        else:
            print(f"\n   📁 Temp mantidos em: {temp_dir}")


if __name__ == "__main__":
    main()
