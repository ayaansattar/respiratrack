# Data (not stored in git; too large)
Place the datasets here to rerun training (`RUN_PIPELINE = True` in the notebook):
- `data/a4/`: A4 respiratory clips (`manifest.csv`, `cough/`, `speech/`, `throat_clear/`), from the course.
- `data/flusense16k/`: FluSense subset (`audio/*.flac`, `metadata.csv`), made with the FluSense annotations
  (https://github.com/Forsad/FluSense-data) and audio; ask the team for the 140 MB zip.
- `data/ESC-50/`: https://github.com/karolpiczak/ESC-50 (`audio/`, `meta/esc50.csv`).
- `data/our_recordings/`: our test recordings + `notes.csv` (file, coughs, throat_clears, episodes).
Not needed for the dashboard: it only uses `out/` and `src/`.
