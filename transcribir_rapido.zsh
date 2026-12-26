#!/bin/zsh
# Transcripción local (MLX). Uso: transcribir_rapido.zsh AUDIO [más audios] [--modo doble|preciso|veloz|rapido] [--marcas 60] [--lote N] [--limpio] ...
#
# Por omisión el modo es «doble»: para cada audio corre primero `veloz` y deja
# un borrador para leer enseguida, AUDIO__borrador_veloz.txt; después corre `preciso` sobre todo el audio y deja la
# versión definitiva, AUDIO__transcripcion_local.txt, sin borrar el borrador. Los dos modelos corren uno tras otro,
# en procesos separados, nunca a la vez. Si un borrador terminado ya existe (por ejemplo al retomar), no se rehace.
#
# Desde el 07-12-2026 los motores son Cohere Transcribe 2: veloz = Transcribe 2 Nano, preciso = Transcribe 2 a
# 8 bits, rapido = otro nombre de veloz. Todo corre en .venv. Antes eran Canary (veloz) y Qwen3-ASR
# (rapido y preciso).
# Detalle y opciones: transcribir_rapido.py --help
AQUI="${0:A:h}"
export PATH="/opt/homebrew/bin:$PATH"
PY="$AQUI/.venv/bin/python"
SCRIPT="$AQUI/transcribir_rapido.py"

modo=""; salida=""; archivos=(); opciones=()
args=("$@")
for ((k = 1; k <= $#args; k++)); do
  a="${args[k]}"
  case "$a" in
    --modo) modo="${args[k+1]}"; ((k++)) ;;
    --modo=*) modo="${a#--modo=}" ;;
    --salida) salida="${args[k+1]}"; ((k++)) ;;
    --salida=*) salida="${a#--salida=}" ;;
    --marcas|--desde|--hasta|--glosario|--idioma|--lote) opciones+=("$a" "${args[k+1]}"); ((k++)) ;;
    -h|--help) exec "$PY" -I "$SCRIPT" --help ;;
    -*) opciones+=("$a") ;;
    *) archivos+=("$a") ;;
  esac
done
[[ -z "$modo" ]] && modo="doble"

if [[ "$modo" != "doble" ]]; then
  exec "$PY" -I "$SCRIPT" "$@"
fi

(( $#archivos )) || { print -u2 "falta el audio"; exit 2 }
[[ -n "$salida" && $#archivos -gt 1 ]] && { print -u2 "--salida solo admite un archivo de entrada"; exit 2 }
fallos=0
for f in "${archivos[@]}"; do
  [[ -f "$f" ]] || { print -u2 "no existe: $f"; fallos=1; continue }
  defarg=()
  if [[ -n "$salida" ]]; then
    ext="${salida:e}"; [[ -z "$ext" ]] && ext="txt"
    bor="${salida:r}__borrador_veloz.$ext"; defarg=(--salida "$salida")
  else
    dir="${f:A:h}"; [[ -w "$dir" ]] || dir="$PWD"
    bor="$dir/${f:t:r}__borrador_veloz.txt"
  fi
  if [[ -f "$bor" && ! -f "$bor.estado" ]]; then
    print "== 1/2 borrador: ya existe, no se rehace · ${bor:t}"
  else
    print "== 1/2 borrador (veloz) · ${f:t}"
    if "$PY" -I "$SCRIPT" "$f" --modo veloz --salida "$bor" "${opciones[@]}"; then
      print "   borrador listo para leer; sigue la versión definitiva con preciso"
    else
      print -u2 "   el borrador falló; sigue igual la versión definitiva"
    fi
  fi
  print "== 2/2 definitiva (preciso) · ${f:t}"
  "$PY" -I "$SCRIPT" "$f" --modo preciso "${defarg[@]}" "${opciones[@]}" || fallos=1
done
exit $fallos
