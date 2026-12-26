# Transcripción local

Transcribe audios y videos largos en una Mac modesta, sin internet y sin pagar un servicio. Está medido con notas de voz en español de Costa Rica.

```bash
./transcribir_rapido.zsh reunion.m4a
```

Primero deja un **borrador** para leer enseguida y después la **versión definitiva**, más precisa. Los dos quedan junto al audio, con marcas de tiempo.

## Qué hace

- **Retoma donde quedó** si se interrumpe, y nunca sobrescribe una transcripción terminada.
- **Lee audios de horas** por bloques de cinco minutos, cortando donde hay silencio.
- **Acepta lo que lea ffmpeg:** m4a, mp3, opus, wav, mp4.
- **Un guardián contra repeticiones** corta el tramo si el modelo se queda en bucle.

## Los dos modos

| Modo | Modelo | Velocidad | Diferencia con Scribe v2 | Memoria |
|---|---|---|---|---|
| `veloz` | Cohere Transcribe 2 Nano | unas 40 veces el tiempo real | 14,6 % | 1,2 GB |
| `preciso` | Cohere Transcribe 2 a 8 bits | unas 16 veces el tiempo real | 13,0 % | 2,8 GB |

Medido el 7 de diciembre de 2026 en una MacBook Air M4 de 16 GB. La referencia es otra transcripción automática (Scribe v2), así que el porcentaje mide cuánto se apartan y no el error exacto.

## Qué necesita

Una Mac con Apple Silicon, Python 3.11, 3.12 o 3.13, `ffmpeg` (`brew install ffmpeg`) y unos 10 GB libres para la instalación. Se instala una sola vez, con internet:

```bash
./instalar.zsh
```

El instalador baja el modelo chico y cuantiza el grande a 8 bits en tu Mac. Después todo funciona sin red.

## Opciones útiles

```bash
./transcribir_rapido.zsh audio.m4a --modo veloz              # solo el borrador
./transcribir_rapido.zsh audio.m4a --desde 10:00 --hasta 25:00
./transcribir_rapido.zsh audio.m4a --marcas 0 --limpio       # texto corrido, sin muletillas
./transcribir_rapido.zsh audio.m4a --idioma en
```

`decodificador_lote_cohere.py` escribe varios tramos a la vez y acelera el modo veloz cerca de 1,3 veces. Las transcripciones automáticas traen errores, sobre todo en nombres y cifras: revisalas antes de citarlas.

Los modelos son de [Cohere](https://huggingface.co/CohereLabs) (Apache 2.0) y corren con [mlx-audio](https://github.com/Blaizzy/mlx-audio).

Hecho por Casa Sánchez Zamora con [Claude Code](https://claude.com/claude-code).
