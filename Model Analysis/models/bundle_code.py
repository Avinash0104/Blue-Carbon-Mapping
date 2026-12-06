"""Collect the training code (and the Kaggle notebook) into one folder to upload as a second, small Kaggle dataset.

    python models/bundle_code.py          -> data/unet/code_bundle/  and  data/unet/code_bundle.zip
Upload it again whenever the training code changes (before the tuning runs only, ideally); the 2.7 GB data package
does not need to be uploaded again.
"""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNETS = HERE / "unets"
OUT = HERE.parent / "data" / "unet" / "code_bundle"
NOTEBOOK = "kaggle_run.ipynb"
FILES = ["unet.yaml", "unet_blocks.py", "unet_data.py", "unet_loss.py", "unet_train.py", "unet_run.py",
         "attention_unet/attention_unet.py", "nested_unet/nested_unet.py"]


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    files = [(UNETS / name, name) for name in FILES] + [(HERE / NOTEBOOK, NOTEBOOK)]
    for source, name in files:                   # the bundle keeps the layout of models/unets/, with the notebook beside it
        (OUT / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, OUT / name)
    shutil.make_archive(str(OUT), "zip", OUT)
    print(f"wrote {OUT} and {OUT}.zip ({len(files)} files)")


if __name__ == "__main__":
    main()
