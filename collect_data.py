"""Fill data/midi/classical with public-domain Bach chorales bundled with music21.

For jazz (or more classical), copy your own .mid files into data/midi/<genre>/.
"""
import argparse

from music21 import corpus

import config


def main(limit: int):
    out = config.MIDI_DIR / "classical"
    out.mkdir(parents=True, exist_ok=True)
    (config.MIDI_DIR / "jazz").mkdir(parents=True, exist_ok=True)

    saved = 0
    for path in corpus.getComposer("bach"):
        if saved >= limit:
            break
        try:
            corpus.parse(path).write("midi", fp=out / f"{path.stem}.mid")
            saved += 1
        except Exception as exc:
            print(f"skipped {path.name}: {exc}")
    print(f"Saved {saved} MIDI files to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    main(ap.parse_args().limit)
