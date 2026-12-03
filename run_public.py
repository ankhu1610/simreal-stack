"""Public real-robot data: download -> harmonise -> offline BC training/evaluation.

  python run_public.py            # all stages
  python run_public.py fetch      # only download (skips files already present)

Sources (LeRobot v3 format, Hugging Face Hub), pinned in registry/public_embodiments.yaml:
  lerobot/svla_so100_pickplace (apache-2.0)   lerobot/aloha_static_coffee (mit)
Source-file SHA-256 hashes are recorded in data/datasets/public_real.manifest.json.
"""
import json
import sys
import urllib.request
from pathlib import Path

from simstack.data.public import harmonize_public, load_registry

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw_public"
REG = ROOT / "registry/public_embodiments.yaml"
FILES = ("meta/info.json", "data/chunk-000/file-000.parquet")


def fetch():
    for emb, e in load_registry(REG)["embodiments"].items():
        for f in FILES:
            dst = RAW / e["dataset"].split("/")[1] / f
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{e['dataset']}/resolve/main/{f}"
            print("download", url)
            urllib.request.urlretrieve(url, dst)


def harmonise():
    m = harmonize_public(RAW, REG, ROOT / "data/datasets")
    print("version", m["version"])
    for emb, v in m["embodiments"].items():
        print(emb, v["episodes"], json.dumps(v["findings"]))


def train():
    import runpy
    sys.argv = [sys.argv[0], str(ROOT)]
    runpy.run_module("simstack.public_train", run_name="__main__")


STAGES = {"fetch": fetch, "harmonise": harmonise, "train": train}

if __name__ == "__main__":
    for s in (sys.argv[1:] or list(STAGES)):
        STAGES[s]()
