#!/usr/bin/env python3
"""
Buscar un tema, persona o frase dentro de un video y obtener los
intervalos de tiempo donde se habló de eso.

Tres fuentes de transcripción, en orden de costo:
  1. Subtítulos .srt / .vtt (si el video ya los trae, no transcribes nada)
  2. JSON de segmentos estilo Whisper: [{"start": 0.0, "end": 4.2, "text": "..."}]
  3. Audio/video local, transcrito con faster-whisper (opcional, CPU)

La búsqueda es TF-IDF puro (sin dependencias): agrupa los segmentos en
ventanas de ~45 segundos con traslape, puntúa cada ventana contra tu
consulta y devuelve los mejores intervalos con su texto.

Uso:
    python buscar_en_video.py video.srt "inflación en México"
    python buscar_en_video.py segmentos.json "qué dijo de Banxico" --url https://youtu.be/XXXX
    python buscar_en_video.py entrevista.mp4 "Cambridge Analytica" --modelo small
    python buscar_en_video.py --demo "tasas de interés"
"""

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- texto

STOP = set(
    "de la el en y a los del se las por un para con no una su al es lo como "
    "más pero sus le ya o este sí porque esta entre cuando muy sin sobre "
    "también me hasta hay donde quien desde todo nos durante uno ni contra "
    "ese eso ante ellos esto mí antes algunos qué unos yo otro otras otra "
    "él tanto esa estos mucho quienes nada muchos cual poco ella estar "
    "estas algunas algo nosotros mi mis tú te ti tu tus ellas nosotras "
    "vosotros vosotras os mío mía tuyo tuya suyo suya nuestro nuestra "
    "vuestro vuestra esos esas estoy estás está estamos estáis están".split()
)


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def tokens(texto: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", normalizar(texto))
            if len(t) > 2 and t not in STOP]


def fmt(segundos: float) -> str:
    s = int(segundos)
    h, m, s = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------- fuentes

def leer_srt_vtt(ruta: Path) -> list[dict]:
    texto = ruta.read_text(encoding="utf-8", errors="ignore")
    # Los subtítulos automáticos de YouTube traen líneas en blanco dentro
    # del cue y ajustes tras el tiempo (align:start position:0%); el
    # patrón acepta ambas cosas y captura hasta el siguiente cue.
    patron = re.compile(
        r"(\d{1,2}):(\d{2}):(\d{2})[.,](\d{1,3})\s*-->\s*"
        r"(\d{1,2}):(\d{2}):(\d{2})[.,](\d{1,3})[^\n]*\n"
        r"(.*?)(?=\n\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}\s*-->|\Z)",
        re.S,
    )
    segmentos = []
    for m in patron.finditer(texto):
        ini = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) \
            + int(m.group(4).ljust(3, "0")) / 1000
        fin = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) \
            + int(m.group(8).ljust(3, "0")) / 1000
        limpio = re.sub(r"<[^>]+>", "", m.group(9))
        limpio = " ".join(limpio.split())
        if not limpio:
            continue
        # YouTube auto repite el texto anterior en cada cue; quita el
        # prefijo ya visto para quedarte solo con lo nuevo dicho.
        if segmentos and limpio.startswith(segmentos[-1]["text"]):
            nuevo = limpio[len(segmentos[-1]["text"]):].strip()
            if not nuevo:
                segmentos[-1]["end"] = max(segmentos[-1]["end"], fin)
                continue
            limpio = nuevo
        segmentos.append({"start": ini, "end": fin, "text": limpio})
    return segmentos


def leer_json(ruta: Path) -> list[dict]:
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    if isinstance(datos, dict):            # formato completo de Whisper
        datos = datos.get("segments", [])
    return [{"start": float(d["start"]), "end": float(d["end"]),
             "text": d["text"].strip()} for d in datos if d.get("text", "").strip()]


def transcribir(ruta: Path, modelo: str) -> list[dict]:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("Para transcribir audio instala: pip install faster-whisper\n"
                 "O pasa un .srt/.vtt/.json si el video ya trae subtítulos.")
    print(f"Transcribiendo con faster-whisper '{modelo}' en CPU…", file=sys.stderr)
    m = WhisperModel(modelo, device="cpu", compute_type="int8")
    segmentos, info = m.transcribe(str(ruta), language="es", vad_filter=True)
    salida = [{"start": s.start, "end": s.end, "text": s.text.strip()}
              for s in segmentos if s.text.strip()]
    # Guarda la transcripción para no volver a transcribir el mismo video.
    destino = ruta.with_suffix(".segmentos.json")
    destino.write_text(json.dumps(salida, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    print(f"Transcripción guardada en {destino} "
          f"({len(salida)} segmentos, idioma {info.language})", file=sys.stderr)
    return salida


def cargar(ruta: Path, modelo: str) -> list[dict]:
    ext = ruta.suffix.lower()
    if ext in (".srt", ".vtt"):
        return leer_srt_vtt(ruta)
    if ext == ".json":
        return leer_json(ruta)
    return transcribir(ruta, modelo)


# ---------------------------------------------------------------- búsqueda

def ventanas(segmentos: list[dict], duracion: float = 45.0) -> list[dict]:
    """Agrupa segmentos en ventanas de ~45 s que avanzan la mitad,
    para que un tema partido entre dos ventanas no se pierda."""
    if not segmentos:
        return []
    salida, i = [], 0
    while i < len(segmentos):
        inicio = segmentos[i]["start"]
        j = i
        while j < len(segmentos) and segmentos[j]["end"] - inicio <= duracion:
            j += 1
        grupo = segmentos[i:max(j, i + 1)]
        salida.append({
            "start": grupo[0]["start"],
            "end": grupo[-1]["end"],
            "text": " ".join(s["text"] for s in grupo),
            "segmentos": grupo,
        })
        if j >= len(segmentos):
            break
        # Avanza hasta pasar la mitad de la ventana (traslape del 50 %).
        mitad = inicio + duracion / 2
        i = next((k for k in range(i + 1, len(segmentos))
                  if segmentos[k]["start"] >= mitad), len(segmentos))
    return salida


def buscar(segmentos: list[dict], consulta: str, top: int = 5) -> list[dict]:
    docs = ventanas(segmentos)
    if not docs:
        return []
    conteos = [Counter(tokens(d["text"])) for d in docs]
    n = len(docs)
    df = Counter()
    for c in conteos:
        df.update(c.keys())
    idf = {t: math.log((n + 1) / (f + 1)) + 1 for t, f in df.items()}

    def vector(conteo: Counter) -> dict:
        total = sum(conteo.values()) or 1
        return {t: (f / total) * idf.get(t, math.log(n + 1) + 1)
                for t, f in conteo.items()}

    q = vector(Counter(tokens(consulta)))
    norma_q = math.sqrt(sum(v * v for v in q.values())) or 1.0
    resultados = []
    for doc, conteo in zip(docs, conteos):
        v = vector(conteo)
        norma = math.sqrt(sum(x * x for x in v.values())) or 1.0
        puntaje = sum(q[t] * v.get(t, 0.0) for t in q) / (norma_q * norma)
        if puntaje > 0:
            resultados.append({**doc, "puntaje": puntaje})
    resultados.sort(key=lambda r: -r["puntaje"])

    # Quita resultados que se traslapan con uno mejor ya elegido.
    elegidos = []
    for r in resultados:
        if any(r["start"] < e["end"] and e["start"] < r["end"] for e in elegidos):
            continue
        elegidos.append(r)
        if len(elegidos) >= top:
            break
    # Afina cada intervalo a los segmentos que sí mencionan la consulta.
    terminos = set(tokens(consulta))
    for r in elegidos:
        hits = [s for s in r.pop("segmentos")
                if terminos & set(tokens(s["text"]))]
        if hits:
            r["start"], r["end"] = hits[0]["start"], hits[-1]["end"]
            r["text"] = " ".join(s["text"] for s in hits)
    return sorted(elegidos, key=lambda r: r["start"])


# ---------------------------------------------------------------- demo

DEMO = [
    {"start": 0, "end": 8, "text": "Bienvenidos, hoy hablamos de economía y de historia."},
    {"start": 8, "end": 20, "text": "Primero un repaso de la inflación en México durante los años ochenta."},
    {"start": 20, "end": 34, "text": "La inflación llegó a tres dígitos y el Banco de México subió las tasas de interés."},
    {"start": 34, "end": 48, "text": "Eso encareció el crédito y frenó la inversión de las empresas."},
    {"start": 48, "end": 63, "text": "Cambiando de tema, hablemos de los mapas antiguos de la ciudad."},
    {"start": 63, "end": 78, "text": "El plano de 1869 muestra cómo creció la mancha urbana hacia el norte."},
    {"start": 78, "end": 95, "text": "Volviendo a las tasas de interés, hoy Banxico las mantiene altas por la inflación."},
    {"start": 95, "end": 110, "text": "Y con eso cerramos, gracias por acompañarnos."},
]


def main() -> None:
    p = argparse.ArgumentParser(description="Busca un tema dentro de un video.")
    p.add_argument("fuente", nargs="?", help="archivo .srt, .vtt, .json o audio/video")
    p.add_argument("consulta", help="tema, persona o frase a buscar")
    p.add_argument("--url", help="URL del video (YouTube) para ligar al segundo exacto")
    p.add_argument("--modelo", default="small",
                   help="modelo de faster-whisper si hay que transcribir (default: small)")
    p.add_argument("--top", type=int, default=5, help="máximo de intervalos")
    p.add_argument("--demo", action="store_true", help="usa una transcripción de ejemplo")
    args = p.parse_args()

    if args.demo:
        segmentos = DEMO
    elif args.fuente:
        segmentos = cargar(Path(args.fuente), args.modelo)
    else:
        p.error("pasa un archivo o usa --demo")

    if not segmentos:
        sys.exit("No se encontraron segmentos en la fuente.")

    resultados = buscar(segmentos, args.consulta, top=args.top)
    if not resultados:
        print(f"Nada sobre «{args.consulta}» en {len(segmentos)} segmentos.")
        return

    print(f"«{args.consulta}» — {len(resultados)} intervalo(s):\n")
    for r in resultados:
        linea = f"[{fmt(r['start'])} – {fmt(r['end'])}]  (puntaje {r['puntaje']:.3f})"
        if args.url:
            sep = "&" if "?" in args.url else "?"
            linea += f"  {args.url}{sep}t={int(r['start'])}s"
        print(linea)
        print(f"  {r['text']}\n")


if __name__ == "__main__":
    main()
