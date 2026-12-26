#!/usr/bin/env python3
"""Transcripción local con Cohere Transcribe 2 sobre MLX, para la MacBook M4 de 16 GB.

Uso:
    transcribir_rapido.zsh AUDIO_O_VIDEO [más archivos]
        [--modo veloz|preciso|rapido]  veloz = Transcribe 2 Nano (0,45B): en el banco del 07-12-2026 se aparta de
                                  Scribe un 14,6 % y va a unas 40 veces el tiempo real con 1,2 GB.
                                  preciso = Transcribe 2 (2,15B) a 8 bits: 13,0 %, el más exacto medido en
                                  esta Mac, con 2,8 GB. rapido = otro nombre de veloz (por omisión en el .py)
        [--salida ARCHIVO.txt]    solo con un archivo de entrada; si falta, queda junto al audio
        [--marcas SEGUNDOS]       marca de tiempo cada tantos segundos (60 por defecto; 0 = texto corrido)
        [--desde H:MM:SS] [--hasta H:MM:SS]
        [--idioma es|auto|en|...] idioma del audio (Spanish y es valen igual; auto deja que el modelo lo detecte)
        [--limpio]                quita muletillas y repeticiones (por omisión se transcribe literal)
        [--lote N]                tramos de hasta 35 s cuyo texto se escribe a la vez. Por omisión 8 en veloz
                                  (×1,3 medido) y 1 en preciso (la librería tal cual: ahí el lote da menos de
                                  un 10 % y cambia alguna palabra). Ver decodificador_lote_cohere.py
        [--sin-glosario] [--glosario "..."]   se aceptan y se ignoran: el modelo no admite glosario

Hasta el 07-12-2026 los modos eran Canary-1B-v2 (veloz) y Qwen3-ASR 0.6B y 1.7B (rapido y preciso), con
glosario. Se cambiaron por Cohere Transcribe 2, que fue más exacto en el mismo banco.

  * Trabaja sin red (HF_HUB_OFFLINE): sirve sin internet y sin pagar un servicio.
  * Decodifica con ffmpeg directo a memoria por bloques de 5 min, corta cada bloque en el punto
    de menor energía (no parte palabras ni duplica frases) y reutiliza el modelo ya cargado.
  * Escribe conforme avanza y retoma donde quedó si se interrumpe (archivo .estado junto a la salida).

No sobrescribe: si la salida ya existe terminada, escribe __v2, __v3...
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))  # decodificador_lote_cohere.py (el lanzador corre con -I, que no agrega la carpeta del script)

MODOS = {
    "veloz": ("mlx-community/cohere-transcribe-2.0-nano-bf16", "Cohere Transcribe 2 Nano (MLX, bf16)"),
    "preciso": (str(AQUI / "modelos" / "cohere-transcribe-2.0-8bit"), "Cohere Transcribe 2 (MLX, 8 bits)"),
}
ALIAS = {"rapido": "veloz"}
IDIOMAS = {"spanish": "es", "español": "es", "espanol": "es", "english": "en", "inglés": "en", "french": "fr", "portuguese": "pt",
           "german": "de", "italian": "it", "auto": "auto"}
CODIGOS = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
LOTE_POR_MODO = {"veloz": 8, "preciso": 1}
SR = 16000
BLOQUE = 300   # segundos de audio por pasada; el modelo los subdivide en tramos de ~30 s
MARGEN = 4     # ventana, a cada lado del final del bloque, donde se busca el punto de corte


def seg(t):
    """'1:02:03', '62:03' o '3723' -> segundos."""
    p = [float(x) for x in str(t).split(":")]
    return sum(v * 60 ** i for i, v in enumerate(reversed(p)))


def marca(s):
    s = int(s)
    return f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def duracion(ruta):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nw=1:nk=1", str(ruta)], capture_output=True, text=True)
    return float(r.stdout.strip())


def decodificar(ruta, ini, dur):
    """Tramo [ini, ini+dur) como float32 mono a 16 kHz, sin archivos temporales."""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{ini:.3f}", "-t", f"{dur:.3f}",
                          "-i", str(ruta), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def punto_de_corte(a):
    """Índice del tramo más silencioso de 0,3 s dentro de la ventana final del bloque."""
    z0 = (BLOQUE - MARGEN) * SR
    zona = a[z0:]
    v = SR // 10
    n = len(zona) // v
    if n < 4:
        return len(a)
    e = (zona[: n * v].reshape(n, v) ** 2).mean(axis=1)
    k = int(np.argmin(np.convolve(e, np.ones(3) / 3, mode="valid"))) + 1
    return z0 + k * v + v // 2


def ruta_salida(entrada, pedida):
    base = Path(pedida) if pedida else entrada.with_name(entrada.stem + "__transcripcion_local.txt")
    if pedida is None and not os.access(base.parent, os.W_OK):
        base = Path.cwd() / base.name
    out, n = base, 1
    while out.exists() and not out.with_name(out.name + ".estado").exists():
        n += 1
        out = base.with_name(f"{base.stem}__v{n}{base.suffix}")
    return out


def transcribir(s, motor, entrada, out, a):
    dur = duracion(entrada)
    ini, fin = (seg(a.desde) if a.desde else 0.0), min(dur, seg(a.hasta) if a.hasta else dur)
    estado = out.with_name(out.name + ".estado")
    pos, ultima = ini, None
    if estado.exists():
        e = json.loads(estado.read_text())
        pos, ultima = e["pos"], e.get("ultima_marca")
        print(f"  retomando en {marca(pos)}", flush=True)
    else:
        out.write_text(f"Transcripción local · {entrada.name}\nMotor: {motor} · sin glosario"
                       f" · tramo {marca(ini)}–{marca(fin)} de {marca(dur)} · "
                       f"{time.strftime('%Y-%m-%d %H:%M')}\nBorrador automático sin revisar: puede traer errores de "
                       f"nombres y cifras.\n\n", encoding="utf8")
        estado.write_text(json.dumps({"pos": pos, "ultima_marca": None}))
    idioma = IDIOMAS.get(a.idioma.lower(), a.idioma.lower())
    estilo = "clean" if a.limpio else "verbatim"
    t0, hecho, truncados = time.time(), 0.0, 0
    with open(out, "a", encoding="utf8") as f:
        while pos < fin - 0.5:
            pedir = min(BLOQUE + MARGEN, fin - pos)
            x = decodificar(entrada, pos, pedir)
            if len(x) < SR // 2:
                break
            ultimo = pos + pedir >= fin - 0.01 or len(x) < (BLOQUE + MARGEN - 1) * SR
            corte = len(x) if ultimo else punto_de_corte(x)
            if a.lote > 1:
                from decodificador_lote_cohere import transcribir_por_lotes
                r = transcribir_por_lotes(s, x[:corte], idioma=idioma, modo=estilo, lote=a.lote, codificar_apilado=False)
                truncados += r.guardian
            else:
                r = s.generate(x[:corte], language=idioma, transcript_mode=estilo)
            for c in r.segments:
                texto = c["text"].strip()
                if not texto:
                    continue
                t = pos + c["start"]
                if a.marcas and (ultima is None or t - ultima >= a.marcas):
                    f.write(("" if ultima is None else "\n\n") + f"[{marca(t)}] ")
                    ultima = t
                f.write(texto + " ")
            f.flush()
            pos += corte / SR
            hecho += corte / SR
            estado.write_text(json.dumps({"pos": pos, "ultima_marca": ultima}))
            dt = time.time() - t0
            print(f"  {marca(pos)} de {marca(fin)} · {hecho / dt:.1f}× tiempo real", flush=True)
            if ultimo:
                break
        f.write("\n")
    estado.unlink(missing_ok=True)
    dt = time.time() - t0
    aviso = f" · {truncados} tramo(s) cortados por el guardián de repeticiones, revisar" if truncados else ""
    print(f"  listo: {hecho / 60:.1f} min de audio en {dt / 60:.1f} min ({hecho / max(dt, 1e-6):.1f}× tiempo real){aviso}\n"
          f"  {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Transcripción local con Cohere Transcribe 2 (MLX).")
    p.add_argument("archivos", nargs="+")
    p.add_argument("--modo", choices=list(MODOS) + list(ALIAS), default="rapido")
    p.add_argument("--salida")
    p.add_argument("--marcas", type=int, default=60)
    p.add_argument("--desde")
    p.add_argument("--hasta")
    p.add_argument("--sin-glosario", action="store_true")
    p.add_argument("--glosario")
    p.add_argument("--idioma", default="Spanish")
    p.add_argument("--lote", type=int)
    p.add_argument("--limpio", action="store_true")
    a = p.parse_args()
    if a.salida and len(a.archivos) > 1:
        sys.exit("--salida solo admite un archivo de entrada")
    entradas = [Path(x).expanduser() for x in a.archivos]
    for e in entradas:
        if not e.is_file():
            sys.exit(f"no existe: {e}")

    a.modo = ALIAS.get(a.modo, a.modo)
    if IDIOMAS.get(a.idioma.lower(), a.idioma.lower()) not in CODIGOS + ("auto",):
        sys.exit(f"idioma no admitido: {a.idioma} (valen {', '.join(CODIGOS)} y auto)")
    if a.glosario or a.sin_glosario:
        print("aviso: Cohere Transcribe 2 no admite glosario; --glosario y --sin-glosario se ignoran", flush=True)
    repo, motor = MODOS[a.modo]
    if a.lote is None:
        a.lote = LOTE_POR_MODO[a.modo]
    t0 = time.time()
    import mlx.core as mx
    mx.set_cache_limit(1 << 30)  # caché acotada: en 16 GB, dos modelos grandes a la vez colgaron el equipo (02-12-2026)
    try:
        from mlx_audio.stt import load
        s = load(repo)
    except Exception as err:
        sys.exit(f"No se pudo cargar {repo} ({type(err).__name__}: {err}).\n"
                 f"El Nano se baja una vez con:\n  HF_HUB_OFFLINE=0 {AQUI}/.venv/bin/hf download mlx-community/cohere-transcribe-2.0-nano-bf16\n"
                 f"El grande a 8 bits lo prepara instalar.zsh.")
    mx.eval(s.parameters())
    print(f"{motor} cargado en {time.time() - t0:.1f} s", flush=True)
    for e in entradas:
        out = ruta_salida(e, a.salida)
        print(f"{e.name} -> {out.name}", flush=True)
        transcribir(s, motor, e, out, a)


if __name__ == "__main__":
    main()
