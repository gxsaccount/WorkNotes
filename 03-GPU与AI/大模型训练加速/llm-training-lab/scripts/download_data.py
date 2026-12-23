"""Download the training corpus into data/train.txt."""
import sys
import urllib.request
from pathlib import Path

URL = "https://cdn.jsdelivr.net/gh/karpathy/char-rnn@master/data/tinyshakespeare/input.txt"


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/train.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as response, out.open("wb") as f:
        f.write(response.read())
    text = out.read_text(encoding="utf-8")
    print(f"{out}: {len(text)} chars, {len(text.encode('utf-8'))} bytes")


if __name__ == "__main__":
    main()
