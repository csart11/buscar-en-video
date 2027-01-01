# Buscar en video

Buscar un tema, una persona o una frase dentro de un video y obtener los
intervalos de tiempo donde se habló de eso, con el texto de cada momento y,
si el video es de YouTube, un link directo al segundo exacto.

La idea nace de un problema concreto: viste un video que menciona cierto
tema, pero no recuerdas en qué momento lo dijeron. En vez de rebobinar,
preguntas y el buscador te devuelve dónde se dijo.

## Cómo funciona

Tres fuentes de transcripción, en orden de costo:

1. **Subtítulos `.srt` / `.vtt`** — si el video ya los trae, no transcribes
   nada. El parser acepta el formato de subtítulos automáticos de YouTube
   (ajustes `align:start position:0%`, tiempos palabra por palabra y texto
   repetido entre cues).
2. **JSON de segmentos estilo Whisper** —
   `[{"start": 0.0, "end": 4.2, "text": "..."}]`.
3. **Audio o video local** — se transcribe con
   [faster-whisper](https://github.com/SYSTRAN/faster-whisper) en CPU
   (modelo `small` por defecto) y la transcripción se guarda en JSON para
   no repetirla.

La búsqueda es **TF-IDF puro, sin dependencias**: agrupa los segmentos en
ventanas de ~45 segundos con traslape, puntúa cada ventana contra la
consulta con similitud coseno, quita traslapes entre resultados y afina
cada intervalo a los segmentos que sí mencionan los términos buscados.

## Uso

Demo incluida, sin archivos:

```bash
python src/buscar_en_video.py --demo "tasas de interés Banxico"
```

Salida real de la demo:

```text
«tasas de interés Banxico» — 2 intervalo(s):

[00:20 – 00:34]  (puntaje 0.180)
  La inflación llegó a tres dígitos y el Banco de México subió las tasas de interés.

[01:18 – 01:35]  (puntaje 0.442)
  Volviendo a las tasas de interés, hoy Banxico las mantiene altas por la inflación.
```

Con un video de YouTube, primero bajas los subtítulos automáticos sin
bajar el video, y luego buscas:

```bash
pip install yt-dlp
yt-dlp --write-auto-subs --sub-lang es --skip-download -o video "https://www.youtube.com/watch?v=XXXX"
python src/buscar_en_video.py video.es.vtt "el tema que buscas" --url "https://www.youtube.com/watch?v=XXXX"
```

Con audio o video local sin subtítulos (requiere `faster-whisper`):

```bash
pip install faster-whisper
python src/buscar_en_video.py entrevista.mp4 "Cambridge Analytica" --modelo small
```

Los archivos de subtítulos y transcripciones no se versionan; el
`.gitignore` excluye `*.vtt`, `*.srt` y `*.segmentos.json`.

## Limitaciones (estado actual: prototipo)

- TF-IDF busca **palabras parecidas, no sinónimos**: si preguntas con otras
  palabras a las que se dijeron en el video, puede no encontrar el momento.
- Todavía no hay resumen: devuelve los intervalos y su texto, tal cual.
- La ruta de transcripción con faster-whisper está escrita según su API,
  pero aún no se ha validado de punta a punta con un video real sin
  subtítulos.

## Trabajo siguiente

1. **Embeddings locales** (p. ej. MiniLM + FAISS) para búsqueda semántica
   que no dependa de las palabras exactas, combinados con el TF-IDF actual
   como buscador híbrido.
2. **Resumen citado con LLM local**: responder la pregunta solo desde los
   fragmentos recuperados, citando cada intervalo, para que cada afirmación
   se pueda verificar saltando al segundo exacto del video.
3. **Biblioteca personal de videos**: indexar varios videos y buscar en
   todos a la vez, no solo en uno.
