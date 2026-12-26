"""All settings in one place."""
from pathlib import Path

ROOT = Path(__file__).parent
MIDI_DIR = ROOT / "data" / "midi"          # one sub-folder per genre
DATA_FILE = ROOT / "data" / "dataset.pkl"
CKPT_FILE = ROOT / "checkpoints" / "model.pt"
OUT_DIR = ROOT / "outputs"

# Preprocessing
GRID = 12               # steps per quarter note (handles 16ths and triplets)
MAX_STEPS = 48          # longest duration / gap = 4 quarter notes
MAX_CHORD = 4           # keep at most this many notes per chord
MIN_TOKEN_COUNT = 3     # rarer chords are reduced to their top note
MIN_PIECE_EVENTS = 32

# Model
SEQ_LEN = 64
EMBED = {"pitch": 256, "dur": 32, "step": 32, "genre": 16}
HIDDEN = 512
LAYERS = 2
DROPOUT = 0.3

# Training
BATCH = 64
EPOCHS = 50
LR = 2e-3
STRIDE = 8
PATIENCE = 8
SEED = 42
