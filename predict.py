"""Read handwritten medicine names.

    python predict.py --images <DIR> --lexicon <FILE> --out preds.csv

Model: TrOCR-base-handwritten fine-tuned on the training split (see README).
Lexicon step: an output that is not in the lexicon is replaced by its nearest lexicon
name only when that name is unique and within 25% edits of the output's length.
Everything else is left as read, so an unclear name stays visibly wrong instead of
turning into a different real medicine.
"""
import argparse, csv, re, sys, urllib.request
from pathlib import Path

import torch
from PIL import Image
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

BASE = "microsoft/trocr-base-handwritten"
WEIGHTS_URL = "https://github.com/praffulomg/BTA/releases/download/v1.0/{}"
WEIGHT_FILES = ("config.json", "generation_config.json", "model.safetensors")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def norm(s):
    return re.sub(r"[^a-z0-9%]+", "", str(s).lower())


def ensure_weights(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in WEIGHT_FILES:
        if not (folder / name).exists():
            print(f"downloading {name} ...", file=sys.stderr)
            try:
                urllib.request.urlretrieve(WEIGHTS_URL.format(name), folder / f"{name}.part")
            except Exception as e:
                sys.exit(f"Could not download weights ({e}). If the repo is private, run:\n"
                         f"  gh release download v1.0 -R praffulomg/BTA -D {folder}")
            (folder / f"{name}.part").rename(folder / name)


def load_lexicon(path):
    """One name per line, or a CSV whose first column holds the names (header optional)."""
    if not path:
        return {}
    text = Path(path).read_text(encoding="utf-8-sig")
    rows = list(csv.reader(text.splitlines())) if path.lower().endswith(".csv") else [[l] for l in text.splitlines()]
    names = [r[0].strip() for r in rows if r and r[0].strip()]
    if names and names[0].lower() in {"name", "names", "medicine", "medicine_name", "text", "label"}:
        names = names[1:]
    lex = {}
    for n in names:
        lex.setdefault(norm(n), n)
    lex.pop("", None)
    return lex


def snap(pred, lex, frac):
    key = norm(pred)
    if not lex or frac <= 0 or key in lex or not key:
        return lex.get(key, pred) if lex else pred
    best = process.extract(key, list(lex), scorer=Levenshtein.distance, limit=2)
    d = best[0][1]
    unique = len(best) == 1 or best[1][1] > d
    return lex[best[0][0]] if unique and d <= frac * len(key) else pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--lexicon", default=None)
    ap.add_argument("--out", default="preds.csv")
    ap.add_argument("--weights", default=str(Path(__file__).parent / "weights"))
    ap.add_argument("--snap", type=float, default=0.25, help="max edits as a share of length; 0 turns snapping off")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    if a.batch <= 0:
        ap.error("--batch must be a positive integer")

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    ensure_weights(Path(a.weights))
    proc = TrOCRProcessor.from_pretrained(BASE)
    model = VisionEncoderDecoderModel.from_pretrained(a.weights).to(dev).eval()
    lex = load_lexicon(a.lexicon)

    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"no images found in {a.images}")
    preds = []
    with torch.no_grad():
        for i in range(0, len(files), a.batch):
            # same input as in training: the full 512x512 crop
            ims = [Image.open(f).convert("RGB").resize((512, 512)) for f in files[i:i + a.batch]]
            px = proc(images=ims, return_tensors="pt").pixel_values.to(dev)
            out = model.generate(px, max_new_tokens=24, num_beams=1, do_sample=False)
            preds += [t.strip() for t in proc.batch_decode(out, skip_special_tokens=True)]

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "prediction"])
        for p, t in zip(files, preds):
            w.writerow([p.name, snap(t, lex, a.snap)])
    print(f"wrote {len(files)} predictions to {a.out} (lexicon: {len(lex)} names, snap: {a.snap})", file=sys.stderr)


if __name__ == "__main__":
    main()
