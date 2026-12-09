"""Convert a finished WAV using the libsndfile bundled with SoundFile."""

import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import soundfile as sf


def export_mp3(source: Path, destination: Path) -> None:
    with NamedTemporaryFile(dir=destination.parent, suffix=".mp3", delete=False) as temporary:
        output = Path(temporary.name)

    try:
        with sf.SoundFile(source) as src, sf.SoundFile(
            output,
            mode="w",
            samplerate=src.samplerate,
            channels=src.channels,
            format="MP3",
            bitrate_mode="CONSTANT",
        ) as dst:
            for block in src.blocks(blocksize=65536, dtype="float32"):
                dst.write(block)
        output.replace(destination)
    finally:
        output.unlink(missing_ok=True)


if __name__ == "__main__":
    export_mp3(Path(sys.argv[1]), Path(sys.argv[2]))
