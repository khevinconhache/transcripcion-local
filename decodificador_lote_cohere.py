"""Decodificador por lotes para Cohere Transcribe 2 y Transcribe 2 Nano en MLX.  (07-12-2026)

mlx-audio 0.6.10 (cohere_asr_v2.generate) corta el audio cada 35 s en un punto de poca energía y procesa los
tramos de uno en uno: espectrograma, codificador y escritura del texto ficha por ficha. Aquí los cortes y el
espectrograma son los mismos, pero el codificador y la escritura corren con varios tramos apilados. Los tramos
pueden ser del mismo audio o de audios distintos, así que una nota de un solo tramo también gana.

Qué se conserva de la librería: los puntos de corte, el espectrograma de cada tramo (se calcula tramo por
tramo, con su mismo ruido de dither, que depende solo del largo), el prompt, la decodificación voraz y la regla
de parada. Con `lote=1` las cuentas son las de la librería.

Qué cambia: los tramos de un grupo se rellenan hasta el más largo (el codificador ya trae máscara para eso) y
las multiplicaciones van apiladas, lo que puede mover el redondeo de la gráfica. Los grupos se arman por largo
parecido para rellenar lo menos posible.

Medido el 07-12-2026, alternando librería y lote en un mismo proceso:
  * Nano: 42,7 veces el tiempo real con la librería y 54 a 56 con lote de 8 (×1,3).
  * Grande a 8 bits: 15,9 con la librería y 17,1 a 17,7 apilando solo la escritura (×1,07 a ×1,11). El codificador
    de 48 capas es el techo: apilarlo no rinde (15,2), pasarlo a float16 tampoco, y el decodificador con pesos
    densos (decodificador_denso) sale más lento (13,4). El grande sin cuantizar llega a 17,5 con 5,3 GB.
  * El texto cambia una o dos palabras en cerca del 10 % de los tramos al apilar (redondeo de bf16); la diferencia
    con Scribe no se mueve (14,6 y 14,6 % el Nano; 13,0 y 13,1 % el grande).
Por eso el codificador corre tramo por tramo salvo que se pida codificar_apilado=True, y el lanzador usa lote de 8
solo en el modo veloz; en preciso usa la librería tal cual.

Guardián: la librería deja 1.024 fichas por tramo sin más control. Aquí el tope es proporcional a la duración
(12 fichas por segundo más 32, nunca más de 1.024; el habla real ronda 4 o 5) y un tramo se corta si repite
12 veces seguidas un patrón de 1 a 12 fichas. En el banco del 07-12-2026 no actuó en ningún tramo.

    from mlx_audio.stt import load
    from decodificador_lote_cohere import transcribir_por_lotes, transcribir_varios
    modelo = load(RUTA)
    r = transcribir_por_lotes(modelo, onda_16k)          # r.text, r.segments, r.guardian
    rs = transcribir_varios(modelo, [onda1, onda2, ...])  # un resultado por audio
"""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

SR = 16000
TRAMO, BUSQUEDA, VENTANA = 35 * SR, 5 * SR, 1600
FICHAS_POR_SEGUNDO, FICHAS_FIJAS, REPETICIONES, PERIODO_MAX = 12, 32, 12, 12


def decodificador_denso(modelo):
    """Devuelve una copia del decodificador con los pesos cuantizados pasados a densos (bf16), o None si ya son densos.

    En el modelo a 8 bits cada multiplicación del decodificador descuantiza los pesos al vuelo, y eso cuesta casi lo
    mismo por cada tramo apilado: el paso con 8 tramos sale 3 veces más caro que con uno. Con los pesos densos el
    paso con 8 tramos cuesta casi lo mismo que con uno. El decodificador es chico (8 capas), así que la copia densa
    ocupa poco. Los valores son los mismos pesos de 8 bits, ya descuantizados: no cambia el modelo, cambia la cuenta."""
    import mlx.nn as nn
    from types import SimpleNamespace as NS
    dec = modelo.model["decoder"]
    cuant = {ruta: m for ruta, m in dec.named_modules() if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding))}
    if not cuant:
        return None
    nuevo = type(dec)(NS(**modelo.config.decoder_config))
    from mlx.utils import tree_flatten
    pesos = {}
    for ruta, v in tree_flatten(dec.parameters()):
        padre = ruta.rsplit(".", 1)[0] if "." in ruta else ""
        if padre in cuant:
            if ruta.endswith(".weight"):
                q = cuant[padre]
                pesos[ruta] = mx.dequantize(q.weight, q.scales, q.biases, q.group_size, q.bits).astype(mx.bfloat16)
            elif ruta.endswith(".bias"):
                pesos[ruta] = v
        else:
            pesos[ruta] = v
    nuevo.load_weights(list(pesos.items()), strict=True)
    nuevo.eval(); mx.eval(nuevo.parameters())
    return nuevo


def cortar(onda):
    """Los mismos cortes que cohere_asr_v2.generate: hasta 35 s, en la ventana de 100 ms con menos energía de los últimos 5 s."""
    cortes, pos, n = [], 0, len(onda)
    while pos < n:
        fin = min(pos + TRAMO, n)
        if fin < n:
            ini = fin - BUSQUEDA
            fin = min(range(ini, fin - VENTANA, VENTANA), key=lambda i: float(mx.mean(onda[i:i + VENTANA] ** 2).item()))
        cortes.append((pos, fin)); pos = fin
    return cortes


def _en_bucle(ids):
    for p in range(1, PERIODO_MAX + 1):
        if len(ids) < p * REPETICIONES:
            break
        cola = ids[-p:]
        if all(ids[-p * (k + 1):len(ids) - p * k] == cola for k in range(1, REPETICIONES)):
            return p
    return 0


def _grupo(modelo, ondas, prompt, tope, codificar_apilado=False):
    """Transcribe un grupo de tramos apilados. Devuelve (fichas por tramo, tramos en que actuó el guardián).
    Con codificar_apilado=False el codificador corre tramo por tramo, como en la librería, y solo se apila la escritura."""
    B = len(ondas)
    tipo = modelo.model["encoder"].subsampler.layers[0].weight.dtype
    if codificar_apilado or B == 1:
        feats, largos = modelo._frontend(ondas)
        codificado, valido, _ = modelo.encode(feats.astype(tipo), largos)
        memoria = modelo.model["decoder"].proj(codificado)
    else:
        mems, vals = [], []
        for o in ondas:
            feats, largos = modelo._frontend([o])
            cod, val, _ = modelo.encode(feats.astype(tipo), largos)
            mem = modelo.model["decoder"].proj(cod); mx.eval(mem)
            mems.append(mem[0]); vals.append(val[0])
        n = max(m.shape[0] for m in mems)
        memoria = mx.stack([mx.pad(m, ((0, n - m.shape[0]), (0, 0))) for m in mems])
        valido = mx.stack([mx.pad(v, (0, n - v.shape[0])) for v in vals])
    cache, ids = modelo.make_cache(), mx.array([prompt] * B)
    limite = [min(tope, int(FICHAS_POR_SEGUNDO * len(o) / SR) + FICHAS_FIJAS) for o in ondas]
    fichas, vivo, cortados = [[] for _ in range(B)], [True] * B, 0
    eos = modelo.config.eos_token_id
    for _ in range(max(limite)):
        logits = modelo.decode(ids, memoria, valido, cache)
        sig = mx.argmax(logits[:, -1], axis=-1)
        for b, t in enumerate(sig.tolist()):
            if not vivo[b]:
                continue
            if t == eos:
                vivo[b] = False; continue
            fichas[b].append(t)
            if len(fichas[b]) >= limite[b]:
                vivo[b] = False; cortados += 1
            elif len(fichas[b]) % 8 == 0 and (p := _en_bucle(fichas[b])):
                fin = len(fichas[b])
                while fin - p >= 0 and fichas[b][fin - p:fin] == fichas[b][-p:]:
                    fin -= p
                fichas[b] = fichas[b][:fin] + fichas[b][-p:] * 2; vivo[b] = False; cortados += 1
        if not any(vivo):
            break
        ids = sig[:, None]
    return fichas, cortados


def transcribir_varios(modelo, audios, idioma="es", modo="verbatim", lote=8, tope=1024, codificar_apilado=False):
    """Transcribe varios audios (arreglos mono a 16 kHz) apilando tramos de todos. Un resultado por audio, en orden."""
    prompt = modelo.prompt_tokens(idioma or "auto", modo)
    tope = min(tope, modelo.config.decoder_config.get("max_position_embeddings", 4096) - len(prompt))
    ondas = [modelo._frontend._normalize_waveform(mx.array(np.asarray(a, dtype=np.float32))) for a in audios]
    trabajos = [(k, a, b) for k, o in enumerate(ondas) for a, b in cortar(o)]
    orden = sorted(range(len(trabajos)), key=lambda j: trabajos[j][1] - trabajos[j][2])  # del más largo al más corto
    textos, guardian = [None] * len(trabajos), 0
    lote = max(1, int(lote))
    for g in range(0, len(orden), lote):
        idx = orden[g:g + lote]
        fichas, cortados = _grupo(modelo, [ondas[trabajos[j][0]][trabajos[j][1]:trabajos[j][2]] for j in idx], prompt, tope, codificar_apilado)
        guardian += cortados
        for j, f in zip(idx, fichas):
            textos[j] = (modelo._tokenizer.decode(f, skip_special_tokens=True).strip(), len(f))
    salidas = [SimpleNamespace(text="", segments=[], generation_tokens=0, guardian=0, language=idioma) for _ in audios]
    for (k, a, b), (texto, n) in zip(trabajos, textos):
        salidas[k].segments.append({"start": a / SR, "end": b / SR, "text": texto}); salidas[k].generation_tokens += n
    sep = "" if idioma in ("ja", "zh") else " "
    for s in salidas:
        s.text = sep.join(x["text"] for x in s.segments)
    if salidas:
        salidas[0].guardian = guardian
    return salidas


def transcribir_por_lotes(modelo, audio, idioma="es", modo="verbatim", lote=8, tope=1024, codificar_apilado=False):
    """Transcribe un audio (arreglo mono a 16 kHz) apilando sus tramos de a `lote`."""
    return transcribir_varios(modelo, [audio], idioma=idioma, modo=modo, lote=lote, tope=tope, codificar_apilado=codificar_apilado)[0]
