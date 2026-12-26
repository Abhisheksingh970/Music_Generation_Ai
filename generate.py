"""Generate new music -> MIDI + WAV."""
import argparse
import os
import random
import subprocess
import sys
import time

import numpy as np
import pretty_midi
import torch
from scipy.io import wavfile

import config
from model import MusicLSTM


def sample(logits, temperature, top_k):
    logits = logits / max(temperature, 1e-5)
    values, indices = torch.topk(logits, min(top_k, logits.size(-1)))
    return indices[torch.multinomial(torch.softmax(values, -1), 1)].item()


@torch.no_grad()
def generate_ids(model, seed, genre, length, temperature, top_k):
    device = next(model.parameters()).device
    g = torch.tensor([genre], device=device)
    logits, state = model(torch.tensor([seed], device=device), g)
    result = []
    for _ in range(length):
        nxt = [sample(l[0, -1], temperature, top_k) for l in logits]
        result.append(nxt)
        logits, state = model(torch.tensor([[nxt]], device=device), g, state)
    return result


def ids_to_midi(ids, vocab, tempo, program):
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    inst = pretty_midi.Instrument(program=program)
    unit = 60.0 / tempo / config.GRID             # seconds per grid step
    t = 0.0
    for p, d, s in ids:
        end = t + vocab["dur"][d] * unit
        for n in vocab["pitch"][p].split("."):
            inst.notes.append(pretty_midi.Note(velocity=80, pitch=int(n), start=t, end=end))
        t += vocab["step"][s] * unit
    midi.instruments.append(inst)
    return midi


def save_wav(midi, path, soundfont=None, rate=44100):
    if soundfont:                                 # realistic sound, needs FluidSynth
        subprocess.run(["fluidsynth", "-ni", "-F", str(path), "-r", str(rate),
                        soundfont, str(path.with_suffix(".mid"))], check=True)
        return
    audio = midi.synthesize(fs=rate)              # simple built-in synth
    audio = audio / (np.abs(audio).max() + 1e-9) * 0.8
    wavfile.write(path, rate, (audio * 32767).astype(np.int16))


def play(path):
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.run(["afplay" if sys.platform == "darwin" else "xdg-open", str(path)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genre", help="folder name, e.g. classical or jazz")
    ap.add_argument("--length", type=int, default=200, help="number of note events")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--tempo", type=float, default=100)
    ap.add_argument("--program", type=int, default=0, help="MIDI instrument (0=piano)")
    ap.add_argument("--soundfont", help="path to .sf2 file (optional)")
    ap.add_argument("--play", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(config.CKPT_FILE, map_location=device, weights_only=True)
    genres, vocab = ck["genres"], ck["vocab"]
    name = args.genre or genres[0]
    if name not in genres:
        raise SystemExit(f"Unknown genre '{name}'. Trained genres: {genres}")
    genre = genres.index(name)

    model = MusicLSTM({k: len(v) for k, v in vocab.items()}, len(genres)).to(device)
    model.load_state_dict(ck["state"])
    model.eval()

    seed = random.choice([s["ids"] for s in ck["seeds"] if s["genre"] == genre])[:32]
    ids = generate_ids(model, seed, genre, args.length, args.temperature, args.top_k)

    config.OUT_DIR.mkdir(exist_ok=True)
    stem = config.OUT_DIR / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    mid, wav = stem.with_suffix(".mid"), stem.with_suffix(".wav")
    midi = ids_to_midi(ids, vocab, args.tempo, args.program)
    midi.write(str(mid))
    save_wav(midi, wav, args.soundfont)
    print(f"Saved:\n  {mid}\n  {wav}")
    if args.play:
        play(wav)


if __name__ == "__main__":
    main()
