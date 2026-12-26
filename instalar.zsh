#!/bin/zsh
# Prepara el entorno y los dos modelos. Se corre una sola vez y necesita internet; después todo funciona sin red.
set -e
AQUI=${0:A:h}; cd $AQUI
PY=""; for p in python3.13 python3.12 python3.11; do command -v $p >/dev/null && { PY=$p; break; }; done
[[ -n $PY ]] || { print -u2 "Falta Python 3.11, 3.12 o 3.13: brew install python@3.13"; exit 69 }
command -v ffmpeg >/dev/null || { print -u2 "Falta ffmpeg: brew install ffmpeg"; exit 69 }
[[ -d .venv ]] || $PY -m venv .venv
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/hf download mlx-community/cohere-transcribe-2.0-nano-bf16          # veloz
mkdir -p modelos
[[ -d modelos/cohere-transcribe-2.0-8bit ]] || .venv/bin/python -m mlx_audio.convert \
  --hf-path mlx-community/cohere-transcribe-2.0-bf16 --mlx-path modelos/cohere-transcribe-2.0-8bit \
  -q --q-bits 8 --model-domain stt                                          # preciso, cuantizado en esta Mac
print "Listo: ./transcribir_rapido.zsh audio.m4a"
