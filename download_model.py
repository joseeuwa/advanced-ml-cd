"""Download and verify the fixed ONNX export and matching tokenizer."""
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent / "assets"
REVISION = "f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445"
BASE = f"https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest/resolve/{REVISION}"
FILES = [
    ("onnx/model_quantized.onnx", "sentiment.onnx",
     "046f7e4cc46b399558fa9b2de966f6b0d42c69e4b01f582bfb4099b01a0bb5d7"),
    ("tokenizer.json", "tokenizer.json",
     "1e6506713f00e34406a757acb80f9f3233c1c3950857d32bbc41bcd419d5d8b6"),
]


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for remote, local, expected in FILES:
        path = ROOT / local
        if not path.is_file() or digest(path) != expected:
            temporary = path.with_suffix(".part")
            try:
                print(f"Downloading {local}", flush=True)
                with urlopen(f"{BASE}/{remote}", timeout=120) as response, temporary.open("wb") as file:
                    copyfileobj(response, file)
                if digest(temporary) != expected:
                    raise RuntimeError(f"Checksum failed for {local}.")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"Verified {local}", flush=True)
