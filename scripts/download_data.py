"""Download the raw datasets into data/raw/ (UCI first, verified GitHub mirrors as fallback)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fairctt.data import download  # noqa: E402

if __name__ == "__main__":
    for name in sys.argv[1:] or ["german", "adult"]:
        p = download(name)
        print(f"{name}: {p} ({os.path.getsize(p) / 2**20:.3f} MB)")
