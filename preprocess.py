"""MIDI files -> sequences of (pitches, duration, step) events.

pitches : notes starting together, e.g. "60.64.67"
duration: how long they sound (in grid units)
step    : time until the next event (in grid units), so rests are preserved
"""
import pickle
import random
from collections import Counter

from music21 import chord, converter, interval, note, pitch

import config


def quantize(quarter_length) -> int:
    return max(1, min(config.MAX_STEPS, round(float(quarter_length) * config.GRID)))


def transpose_to_common_key(score):
    """Move every piece to C major / A minor so patterns are easier to learn."""
    try:
        key = score.analyze("key")
        target = pitch.Pitch("C" if key.mode == "major" else "A")
        semitones = interval.Interval(key.tonic, target).semitones
        semitones = (semitones + 6) % 12 - 6      # take the shortest direction
        return score.transpose(semitones)
    except Exception:
        return score


def midi_to_events(path):
    score = transpose_to_common_key(converter.parse(path))
    onsets = {}                                   # time -> {midi pitch: duration}
    for el in score.flatten().notes:
        if isinstance(el, note.Note):
            pitches = [el.pitch.midi]
        elif isinstance(el, chord.Chord):
            pitches = [p.midi for p in el.pitches]
        else:                                     # drums / unpitched
            continue
        if el.duration.quarterLength <= 0:        # grace notes
            continue
        t = round(float(el.offset) * config.GRID)
        slot = onsets.setdefault(t, {})
        for p in pitches:
            slot[p] = max(slot.get(p, 0), quantize(el.duration.quarterLength))

    times = sorted(onsets)
    events = []
    for i, t in enumerate(times):
        top = sorted(onsets[t])[-config.MAX_CHORD:]
        dur = max(onsets[t][p] for p in top)
        step = times[i + 1] - t if i + 1 < len(times) else dur
        events.append((".".join(map(str, top)), dur, max(1, min(config.MAX_STEPS, step))))
    return events


def build_vocab(pieces):
    counts = Counter(ev[0] for p in pieces for ev in p["events"])
    pitch_vocab = sorted(t for t, c in counts.items()
                         if c >= config.MIN_TOKEN_COUNT or "." not in t)
    return {
        "pitch": pitch_vocab,
        "dur": sorted({ev[1] for p in pieces for ev in p["events"]}),
        "step": sorted({ev[2] for p in pieces for ev in p["events"]}),
    }


def encode(events, vocab):
    index = {k: {v: i for i, v in enumerate(vocab[k])} for k in vocab}
    nearest = lambda k, v: index[k][min(vocab[k], key=lambda x: abs(x - v))]
    out = []
    for pitches, dur, step in events:
        if pitches not in index["pitch"]:
            pitches = pitches.split(".")[-1]      # fall back to the top note
        if pitches in index["pitch"]:
            out.append((index["pitch"][pitches], nearest("dur", dur), nearest("step", step)))
    return out


def main():
    pieces, genres = [], []
    for folder in sorted(d for d in config.MIDI_DIR.glob("*") if d.is_dir()):
        files = sorted(f for f in folder.rglob("*") if f.suffix.lower() in {".mid", ".midi"})
        if not files:
            continue
        genres.append(folder.name)
        for i, f in enumerate(files, 1):
            print(f"\r{folder.name}: {i}/{len(files)}", end="", flush=True)
            try:
                events = midi_to_events(f)
            except Exception as exc:
                print(f"\nskipped {f.name}: {exc}")
                continue
            if len(events) >= config.MIN_PIECE_EVENTS:
                pieces.append({"genre": len(genres) - 1, "events": events})
        print()

    if len(pieces) < 2:
        raise SystemExit("Need at least 2 usable MIDI files. Run collect_data.py first.")

    # Split by piece (not by window) so validation music is truly unseen
    random.Random(config.SEED).shuffle(pieces)
    n_val = max(1, len(pieces) // 10)
    val, train = pieces[:n_val], pieces[n_val:]
    vocab = build_vocab(train)
    for p in pieces:
        p["ids"] = encode(p.pop("events"), vocab)

    config.DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(config.DATA_FILE, "wb") as fh:
        pickle.dump({"train": train, "val": val, "vocab": vocab, "genres": genres}, fh)
    print(f"{len(train)} train / {len(val)} validation pieces | genres: {genres} | "
          f"pitch vocabulary: {len(vocab['pitch'])}")


if __name__ == "__main__":
    main()
