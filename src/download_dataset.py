"""Download the public credit card fraud dataset."""

from pathlib import Path
from urllib.request import urlretrieve


URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
OUTPUT = Path("dataset/creditcard.csv")


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.is_file():
        print(f"Dataset already exists: {OUTPUT}")
        return
    print(f"Downloading {URL} ...")
    urlretrieve(URL, OUTPUT)
    print(f"Saved dataset to: {OUTPUT}")


if __name__ == "__main__":
    main()
