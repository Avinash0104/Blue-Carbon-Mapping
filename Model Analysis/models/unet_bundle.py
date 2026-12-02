"""Collect the training code (and the Kaggle notebook) into one folder to upload as a second, small Kaggle dataset.

    python models/unet_bundle.py          -> data/unet/code_bundle/  and  data/unet/code_bundle.zip
Upload it again whenever the training code changes (before the tuning runs only, ideally); the 2.7 GB data package
does not need to be uploaded again.
"""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "unet" / "code_bundle"
FILES = ["unet.yaml", "unet_blocks.py", "unet_data.py", "unet_loss.py", "unet_train.py", "unet_run.py",
         "attunet/attunet.py", "unetpp/unetpp.py", "unet_kaggle.ipynb"]


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for name in FILES:
        (OUT / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / name, OUT / name)
    shutil.make_archive(str(OUT), "zip", OUT)
    print(f"wrote {OUT} and {OUT}.zip ({len(FILES)} files)")


if __name__ == "__main__":
    main()
