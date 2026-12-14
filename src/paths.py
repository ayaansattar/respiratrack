"""All paths, relative to the project folder (the folder that contains src/)."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
DATA = os.path.join(ROOT, 'data')
A4 = os.path.join(DATA, 'a4')                 # A4 clips: manifest.csv + cough/ speech/ throat_clear/
ESC = os.path.join(DATA, 'ESC-50')            # ESC-50: audio/ + meta/esc50.csv (download separately)
FS = os.path.join(DATA, 'flusense16k') + '/'  # FluSense subset: audio/*.flac + metadata.csv
CACHE = os.path.join(ROOT, 'cache') + '/'
OUT = os.path.join(ROOT, 'out') + '/'
os.makedirs(CACHE, exist_ok=True)
os.chdir(ROOT)                                 # scripts use paths like 'cache/...' and 'out/...'
