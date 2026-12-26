# Music Generation with AI

An LSTM learns note patterns from MIDI files and composes new music.

## Setup
```
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

## Run
```
python collect_data.py                  # Bach chorales -> data/midi/classical
# copy jazz .mid files into data/midi/jazz  (optional)
python preprocess.py                    # MIDI -> note sequences
python train.py                         # train the LSTM
python generate.py --genre classical --play
```
A GPU is recommended for training (Google Colab works). For a quick test:
`python collect_data.py --limit 20` then `python train.py --epochs 2`.

## How it works
| Stage | File | What happens |
|---|---|---|
| Collect | collect_data.py | Exports Bach chorales from the music21 corpus |
| Preprocess | preprocess.py | Transposes to C major / A minor, turns notes into (pitches, duration, step) |
| Model | model.py | Embeddings + 2-layer LSTM + genre input + 3 output heads |
| Train | train.py | Cross-entropy, AdamW, gradient clipping, early stopping |
| Generate | generate.py | Temperature / top-k sampling, saves MIDI and WAV |

## Tips
- Lower `--temperature` (0.7) sounds safer; higher (1.2) sounds more surprising.
- Jazz works only after you add jazz files and rerun preprocess.py and train.py.
  Use a similar number of files per genre.
- MIDI from all instruments is merged into one part; drums are ignored.
- MIDI sources to look at: MAESTRO (classical piano), Weimar Jazz Database.
  Check each dataset's licence before use.
