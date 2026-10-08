#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path
from datetime import datetime
from difflib import SequenceMatcher


# ============================================================
# CONFIGURACIÓN
# ============================================================

DEFAULT_EXE = (
    r"C:\Users\Enrique\Desktop\whisper.cpp\whisper.cpp"
    r"\build\bin\Release\whisper-stream.exe"
)

DEFAULT_MODEL = (
    r"C:\Users\Enrique\Desktop\whisper.cpp\whisper.cpp"
    r"\ggml-large-v3-turbo.bin"
)

DEFAULT_WORKDIR = (
    r"C:\Users\Enrique\Desktop\whisper.cpp\whisper.cpp"
)

DEFAULT_DEVICE = "2"

# Tres segmentos consecutivos idénticos dentro de un bloque
# se consideran una posible alucinación.
DEFAULT_REPEAT_RUN = 3


# ============================================================
# NORMALIZACIÓN
# ============================================================

def normalize(text):
    """
    Normalización usada únicamente para comparar texto.

    Conservamos el texto original para mostrarlo.
    """

    return re.findall(
        r"\w+",
        text.casefold(),
        flags=re.UNICODE
    )


# ============================================================
# REPRESENTACIÓN DE SEGMENTO
# ============================================================

class Segment:

    def __init__(
        self,
        start,
        end,
        text
    ):

        self.start = start
        self.end = end
        self.text = text.strip()

    def normalized_words(self):

        return normalize(
            self.text
        )

    def to_dict(self):

        return {
            "start": self.start,
            "end": self.end,
            "text": self.text
        }


# ============================================================
# REPRESENTACIÓN DE BLOQUE
# ============================================================

class Block:

    def __init__(
        self,
        number,
        t0,
        t1
    ):

        self.number = number
        self.t0 = t0
        self.t1 = t1
        self.segments = []

    def add_segment(
        self,
        segment
    ):

        self.segments.append(
            segment
        )

    def clean_segments(
        self,
        repeat_run=DEFAULT_REPEAT_RUN
    ):

        if not self.segments:
            return

        cleaned = []

        i = 0

        while i < len(self.segments):

            segment = self.segments[i]

            words = segment.normalized_words()

            # Segmento vacío.
            if not words:

                i += 1
                continue

            # ----------------------------------------------
            # Buscar una racha de segmentos idénticos.
            # ----------------------------------------------

            run_end = i + 1

            while run_end < len(self.segments):

                if (
                    self.segments[
                        run_end
                    ].normalized_words()
                    == words
                ):

                    run_end += 1

                else:

                    break

            run_length = run_end - i

            # ----------------------------------------------
            # Racha sospechosa.
            # ----------------------------------------------

            if run_length >= repeat_run:

                # Conservamos el hecho en el objeto para
                # que pueda quedar registrado, pero no lo
                # presentamos como hipótesis limpia.
                i = run_end
                continue

            # ----------------------------------------------
            # Segmento normal.
            # ----------------------------------------------

            cleaned.append(
                segment
            )

            i += 1

        self.segments = cleaned

    def text(self):

        return " ".join(
            segment.text
            for segment in self.segments
        ).strip()

    def words(self):

        return normalize(
            self.text()
        )

    def to_dict(self):

        return {
            "number": self.number,
            "t0": self.t0,
            "t1": self.t1,
            "segments": [
                segment.to_dict()
                for segment in self.segments
            ],
            "text": self.text()
        }


# ============================================================
# PARSER DE WHISPER-STREAM
# ============================================================

class StreamParser:

    START_RE = re.compile(
        r"###\s*Transcription\s+(\d+)"
        r"\s+START\s*\|\s*"
        r"t0\s*=\s*([\d.]+)\s*ms"
        r"\s*\|\s*"
        r"t1\s*=\s*([\d.]+)\s*ms"
    )

    END_RE = re.compile(
        r"###\s*Transcription\s+(\d+)\s+END"
    )

    SEGMENT_RE = re.compile(
        r"\[\s*"
        r"(\d\d:\d\d:\d\d\.\d{3})"
        r"\s*-->\s*"
        r"(\d\d:\d\d:\d\d\.\d{3})"
        r"\s*\]\s*(.*)"
    )

    def __init__(self):

        self.current = None

    @staticmethod
    def timestamp_to_seconds(value):

        hours = int(
            value[0:2]
        )

        minutes = int(
            value[3:5]
        )

        seconds = float(
            value[6:]
        )

        return (
            hours * 3600
            + minutes * 60
            + seconds
        )

    def feed_line(self, line):

        line = line.strip()

        # ----------------------------------------------------
        # START
        # ----------------------------------------------------

        match = self.START_RE.search(
            line
        )

        if match:

            number = int(
                match.group(1)
            )

            t0 = float(
                match.group(2)
            ) / 1000.0

            t1 = float(
                match.group(3)
            ) / 1000.0

            self.current = Block(
                number,
                t0,
                t1
            )

            return None

        # ----------------------------------------------------
        # SEGMENTO
        # ----------------------------------------------------

        match = self.SEGMENT_RE.search(
            line
        )

        if match and self.current:

            start = self.timestamp_to_seconds(
                match.group(1)
            )

            end = self.timestamp_to_seconds(
                match.group(2)
            )

            text = match.group(3).strip()

            self.current.add_segment(
                Segment(
                    start,
                    end,
                    text
                )
            )

            return None

        # ----------------------------------------------------
        # END
        # ----------------------------------------------------

        match = self.END_RE.search(
            line
        )

        if match and self.current:

            block = self.current

            self.current = None

            return block

        return None


# ============================================================
# MERGE DE BLOQUES
# ============================================================

class MergeEngine:

    def __init__(self):

        # Texto confirmado como lista de palabras.
        self.confirmed_words = []

        # Texto original asociado a cada palabra.
        self.confirmed_text = []

        # Última hipótesis limpia.
        self.previous_hypothesis = []

        # Último bloque.
        self.previous_block = None

        # Número de palabras ya confirmadas.
        self.confirmed_count = 0

    @staticmethod
    def common_prefix(
        a,
        b
    ):

        count = min(
            len(a),
            len(b)
        )

        i = 0

        while (
            i < count
            and a[i] == b[i]
        ):

            i += 1

        return i

    def _confirm_stable(self, stable_words):

        if not stable_words:
            return []

        matcher = SequenceMatcher(
            None,
            self.confirmed_words,
            stable_words,
            autojunk=False
        )

        known_prefix = 0

        for match in matcher.get_matching_blocks():
            if (match.b == 0):
                known_prefix = max(
                    known_prefix,
                    match.size
                )

        if known_prefix >= len(stable_words):
            return []

        newly_confirmed = stable_words[known_prefix:]

        self.confirmed_words.extend(
            newly_confirmed
        )

        self.confirmed_text.extend(
            newly_confirmed
        )

        return newly_confirmed

    @staticmethod
    def _overlap_suffix_prefix(a, b):

        maximum = min(
            len(a),
            len(b)
        )

        for size in range(maximum, 0, -1):
            if a[-size:] == b[:size]:
                return size

        return 0

    def process_block(
        self,
        block
    ):

        block.clean_segments()

        current_words = block.words()

        if not current_words:
            self.previous_block = block
            return []

        if not self.previous_hypothesis:
            self.previous_hypothesis = current_words
            self.previous_block = block
            return []

        common = self.common_prefix(
            self.previous_hypothesis,
            current_words
        )

        if common > 0:
            stable_words = self.previous_hypothesis[:common]
        else:
            overlap = self._overlap_suffix_prefix(
                self.previous_hypothesis,
                current_words
            )

            if overlap > 0:
                stable_words = self.previous_hypothesis[:-overlap]
            else:
                stable_words = []

        newly_confirmed = self._confirm_stable(
            stable_words
        )

        self.previous_hypothesis = current_words
        self.previous_block = block

        return newly_confirmed


# ============================================================
# ESCRITOR
# ============================================================

class OutputWriter:

    def __init__(
        self,
        directory
    ):

        self.directory = Path(
            directory
        )

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.raw = (
            self.directory
            / "raw_stdout.log"
        )

        self.blocks = (
            self.directory
            / "segmentos.jsonl"
        )

        self.final = (
            self.directory
            / f"transcript_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt"
        )

        self.debug = (
            self.directory
            / "merge_debug.log"
        )

    def write_raw(
        self,
        data
    ):

        with self.raw.open(
            "ab"
        ) as file:

            file.write(
                data
            )

    def write_block(
        self,
        block
    ):

        with self.blocks.open(
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    block.to_dict(),
                    ensure_ascii=False
                )
                + "\n"
            )

    def write_debug(
        self,
        text
    ):

        with self.debug.open(
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                text
                + "\n"
            )

    def write_confirmed(
        self,
        words,
        block
    ):

        if not words:
            return

        timestamp = (
            block.t0
        )

        hours = int(
            timestamp // 3600
        )

        minutes = int(
            (timestamp % 3600) // 60
        )

        seconds = (
            timestamp % 60
        )

        stamp = (
            f"[{hours:02d}:"
            f"{minutes:02d}:"
            f"{seconds:06.3f}]"
        )

        text = " ".join(
            words
        )

        with self.final.open(
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                f"{stamp} {text}\n"
            )


# ============================================================
# SELFTEST
# ============================================================

def selftest():

    # --------------------------------------------------------
    # Parser de bloque.
    # --------------------------------------------------------

    parser = StreamParser()

    sample = [

        "### Transcription 0 START | "
        "t0 = 0 ms | t1 = 15000 ms",

        "[00:00:00.000 --> 00:00:05.000] Muy buenas tardes.",

        "[00:00:05.000 --> 00:00:10.000] La Universidad Nacional Autónoma de México.",

        "### Transcription 0 END"
    ]

    block = None

    for line in sample:

        result = parser.feed_line(
            line
        )

        if result:

            block = result

    assert block is not None

    assert block.number == 0

    assert len(
        block.segments
    ) == 2

    assert (
        block.text()
        == (
            "Muy buenas tardes. "
            "La Universidad Nacional Autónoma de México."
        )
    )

    # --------------------------------------------------------
    # Prueba de cascada.
    # --------------------------------------------------------

    cascade = Block(
        1,
        0,
        20
    )

    cascade.add_segment(
        Segment(
            0,
            1,
            "Gracias."
        )
    )

    cascade.add_segment(
        Segment(
            1,
            2,
            "Gracias."
        )
    )

    cascade.add_segment(
        Segment(
            2,
            3,
            "Gracias."
        )
    )

    cascade.add_segment(
        Segment(
            3,
            10,
            "Muy buenas tardes."
        )
    )

    cascade.clean_segments()

    assert len(
        cascade.segments
    ) == 1

    assert (
        cascade.segments[0].text
        == "Muy buenas tardes."
    )

    # --------------------------------------------------------
    # Prueba de acuerdo.
    # --------------------------------------------------------

    engine = MergeEngine()

    block1 = Block(
        1,
        0,
        10
    )

    block1.add_segment(
        Segment(
            0,
            5,
            "Muy buenas tardes"
        )
    )

    block1.add_segment(
        Segment(
            5,
            10,
            "La Universidad Nacional"
        )
    )

    block2 = Block(
        2,
        0,
        15
    )

    block2.add_segment(
        Segment(
            0,
            5,
            "Muy buenas tardes"
        )
    )

    block2.add_segment(
        Segment(
            5,
            12,
            "La Universidad Nacional Autónoma"
        )
    )

    engine.process_block(
        block1
    )

    confirmed = engine.process_block(
        block2
    )

    assert confirmed == [
        "muy",
        "buenas",
        "tardes",
        "la",
        "universidad",
        "nacional"
    ]

    print(
        "SELFTEST OK"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--selftest",
        action="store_true"
    )

    parser.add_argument(
        "--exe",
        default=DEFAULT_EXE
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL
    )

    parser.add_argument(
        "--workdir",
        default=DEFAULT_WORKDIR
    )

    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE
    )

    parser.add_argument(
        "--lang",
        default="es"
    )

    parser.add_argument(
        "--length",
        type=int,
        default=30000
    )

    parser.add_argument(
        "--vth",
        type=float,
        default=0.6
    )

    args = parser.parse_args()

    # ========================================================
    # SELFTEST
    # ========================================================

    if args.selftest:

        selftest()

        return

    # ========================================================
    # VALIDAR ARCHIVOS
    # ========================================================

    if not Path(
        args.exe
    ).exists():

        print(
            "ERROR: no se encontró whisper-stream.exe:"
        )

        print(
            args.exe
        )

        sys.exit(1)

    if not Path(
        args.model
    ).exists():

        print(
            "ERROR: no se encontró el modelo:"
        )

        print(
            args.model
        )

        sys.exit(1)

    # ========================================================
    # COMANDO
    # ========================================================

    command = [

        args.exe,

        "-m",
        args.model,

        "-l",
        args.lang,

        "-c",
        args.device,

        "--step",
        "0",

        "--length",
        str(args.length),

        "-vth",
        str(args.vth),

        "-nf"
    ]

    print()
    print(
        "Ejecutando whisper-stream:"
    )
    print()

    print(
        " ".join(
            (
                f'"{item}"'
                if " " in item
                else item
            )
            for item in command
        )
    )

    print()

    # ========================================================
    # COMPONENTES
    # ========================================================

    stream_parser = StreamParser()

    merge = MergeEngine()

    output = OutputWriter(
        args.workdir
    )

    # ========================================================
    # PROCESO
    # ========================================================

    process = subprocess.Popen(

        command,

        cwd=args.workdir,

        stdout=subprocess.PIPE,

        stderr=subprocess.STDOUT,

        bufsize=0
    )

    data_queue = queue.Queue()

    stop = threading.Event()

    # ========================================================
    # LECTOR
    # ========================================================

    def reader():

        while not stop.is_set():

            chunk = process.stdout.read(
                4096
            )

            if not chunk:

                break

            # Guardar RAW inmediatamente.
            output.write_raw(
                chunk
            )

            data_queue.put(
                chunk
            )

        data_queue.put(
            None
        )

    reader_thread = threading.Thread(
        target=reader,
        daemon=True
    )

    reader_thread.start()

    # ========================================================
    # PROCESAMIENTO
    # ========================================================

    try:

        while True:

            chunk = data_queue.get()

            if chunk is None:

                break

            # Mostrar salida original y guardar exactamente
            # la misma salida en el TXT de la sesión.
            visible_text = chunk.decode(
                "utf-8",
                errors="replace"
            )

            sys.stdout.write(
                visible_text
            )

            with output.final.open(
                "a",
                encoding="utf-8"
            ) as file:
                file.write(
                    visible_text
                )

            sys.stdout.flush()

            # ----------------------------------------------
            # Parsear líneas.
            # ----------------------------------------------

            text = chunk.decode(
                "utf-8",
                errors="replace"
            )

            for line in text.splitlines():

                block = stream_parser.feed_line(
                    line
                )

                if block is None:

                    continue

                # ------------------------------------------
                # Guardar bloque completo.
                # ------------------------------------------

                output.write_block(
                    block
                )

                # ------------------------------------------
                # Merge.
                # ------------------------------------------

                newly_confirmed = (
                    merge.process_block(
                        block
                    )
                )

                if newly_confirmed:

                    output.write_confirmed(
                        newly_confirmed,
                        block
                    )

                    output.write_debug(
                        (
                            f"BLOCK {block.number}: "
                            f"CONFIRMED "
                            f"{' '.join(newly_confirmed)}"
                        )
                    )

    except KeyboardInterrupt:

        print()
        print(
            "Deteniendo..."
        )

    finally:

        stop.set()

        if process.poll() is None:

            process.terminate()

        reader_thread.join(
            timeout=2
        )


# ============================================================
# INICIO
# ============================================================

if __name__ == "__main__":

    main()
