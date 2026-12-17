"""Run Guitab (a guitar note detector, github.com/DanieleMorotti/guitab) on one
guitar stem and write its notes as JSON. Earshot calls this with Guitab's own
Python (models/guitab/.venv), since Guitab needs its own versions of things:

    models/guitab/.venv/Scripts/python.exe scripts/guitab_notes.py guitar.wav out.json

Set up once, from the Earshot folder (needs uv; Guitab's weights download by
themselves the first time, and are free for non-commercial use only):

    git clone https://github.com/DanieleMorotti/guitab models/guitab
    cd models/guitab
    uv venv .venv --python 3.11
    uv pip install --python .venv/Scripts/python.exe -r requirements.txt
    uv pip install --python .venv/Scripts/python.exe -e . --no-deps
"""
import json
import sys

from guitab.inference import transcribe_file
from guitab.paths import DEFAULT_CHECKPOINT

wav, out = sys.argv[1], sys.argv[2]
notes = transcribe_file(str(DEFAULT_CHECKPOINT), wav, "cpu")
with open(out, "w") as f:
    json.dump([{"pitch": n["pitch"], "start": n["onset"], "end": n["offset"], "score": n["score"]}
               for n in notes], f)
print(f"Guitab: {len(notes)} notes")
