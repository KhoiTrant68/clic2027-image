"""Build blind-scoring studies from CLIC30 reconstructions as 512x512 crops (CLIC protocol).

One crop per image, same position for the reference and every codec of a study. The position is drawn
from a seeded RNG keyed on the image name, so all studies built with the same --seed use the same crops.

    python experiments/gc_backbone/blind_crops.py --ref data/valid30 --out blind \
        --study "mlicpp-q1=MLIC++ MSE q1:mlicpp/full30/q1/recon,MLIC++ GAN q1:gcb/eval/mlicpp/q1/recon"

Each study lands in <out>/<name> (serve with: python src/clic27/blind_score.py serve --study <out>/<name>);
the cropped inputs and crop positions stay in <out>/_input/<name> for later analysis.
"""
import argparse
import json
from pathlib import Path
import random
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from clic27.blind_score import prepare  # noqa: E402


def parse_study(text):
    name, _, body = text.partition('=')
    codecs = {}
    for part in body.split(','):
        label, _, folder = part.rpartition(':')
        codecs[label.strip()] = Path(folder.strip())
    if not name or len(codecs) < 2:
        raise argparse.ArgumentTypeError(f'Bad --study: {text}')
    return name.strip(), codecs


def crop_box(name, size, crop, seed):
    w, h = size
    rng = random.Random(f'{seed}:{name}')
    cw, ch = min(crop, w), min(crop, h)
    x, y = rng.randrange(0, w - cw + 1), rng.randrange(0, h - ch + 1)
    return x, y, x + cw, y + ch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ref', type=Path, required=True, help='Folder of original PNGs')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--study', type=parse_study, action='append', required=True,
                   help='name=label:folder,label:folder[,...]')
    p.add_argument('--crop', type=int, default=512)
    p.add_argument('--seed', type=int, default=2027)
    a = p.parse_args()
    refs = sorted(f for f in a.ref.iterdir() if f.suffix.lower() == '.png')
    for name, codecs in a.study:
        inp = a.out / '_input' / name
        boxes = {}
        for f in refs:
            with Image.open(f) as im:
                size = im.size
                box = crop_box(f.name, size, a.crop, a.seed)
                (inp / 'reference').mkdir(parents=True, exist_ok=True)
                im.convert('RGB').crop(box).save(inp / 'reference' / f.name)
            boxes[f.name] = box
            for i, (label, folder) in enumerate(codecs.items()):
                with Image.open(folder / f.name) as im:
                    if im.size != size:
                        raise ValueError(f'Size mismatch: {folder / f.name}')
                    (inp / f'c{i}').mkdir(exist_ok=True)
                    im.convert('RGB').crop(box).save(inp / f'c{i}' / f.name)
        cfg = {'reference': 'reference', 'codecs': {label: f'c{i}' for i, label in enumerate(codecs)}}
        (inp / 'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')
        (inp / 'crops.json').write_text(json.dumps({'crop': a.crop, 'seed': a.seed, 'boxes': boxes,
                                                    'sources': {k: str(v) for k, v in codecs.items()}},
                                                   ensure_ascii=False, indent=2), encoding='utf-8')
        m = prepare(inp / 'config.json', a.out / name)
        print(f'{name}: {len(m["images"])} images, codecs {list(codecs)}', flush=True)


if __name__ == '__main__':
    main()
