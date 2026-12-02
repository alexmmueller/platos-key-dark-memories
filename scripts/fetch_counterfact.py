"""Download CounterFact once and cache to data/counterfact.json.

Source: Meng et al., "Locating and Editing Factual Associations in GPT"
(NeurIPS 2022). The JSON is hosted by the Bau Lab at:
    https://rome.baulab.info/data/dsets/counterfact.json
~21k records of the form:
    {
      "case_id": int,
      "requested_rewrite": {
        "prompt": "The native language of {} is",
        "subject": "Danielle Darrieux",
        "target_true": {"id": "...", "str": "French"},
        "target_new":  {"id": "...", "str": "English"},
        "relation_id": "P103"
      },
      "paraphrase_prompts": [...],
      "neighborhood_prompts": [...],
      "attribute_prompts":   [...]
    }
"""
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT = DATA_DIR / "counterfact.json"
URL = "https://rome.baulab.info/data/dsets/counterfact.json"


def main() -> None:
    if OUT.exists():
        with open(OUT) as f:
            data = json.load(f)
        print(f"Already cached: {OUT} ({len(data)} facts)")
        return
    print(f"Downloading from {URL} ...")
    with urllib.request.urlopen(URL) as resp:
        raw = resp.read()
    OUT.write_bytes(raw)
    with open(OUT) as f:
        data = json.load(f)
    print(f"Saved {len(data)} facts to {OUT}")


if __name__ == "__main__":
    main()
