"""Random 1,500-image subset of the AI-TOD test set for the image-level analyses (seed 0).
Creates <DATA['aitod_subset']>/{images,labels}/test and data.yaml (hard links, copies if links fail)."""
import os, random, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import DATA

src, dst = DATA['aitod'], DATA['aitod_subset']
imgs = sorted(os.listdir(src / 'images' / 'test'))
random.Random(0).shuffle(imgs)
sub = sorted(imgs[:1500])
for d in ('images', 'labels'):
    (dst / d / 'test').mkdir(parents=True, exist_ok=True)


def link(a, b):
    if b.exists():
        return
    try:
        os.link(a, b)
    except OSError:
        shutil.copy2(a, b)


for f in sub:
    link(src / 'images' / 'test' / f, dst / 'images' / 'test' / f)
    lb = os.path.splitext(f)[0] + '.txt'
    if (src / 'labels' / 'test' / lb).exists():
        link(src / 'labels' / 'test' / lb, dst / 'labels' / 'test' / lb)
names = [l for l in (src / 'data.yaml').read_text().splitlines()]
yaml = [f'path: {dst.as_posix()}', 'train: images/test', 'val: images/test', 'test: images/test']
keep = False
for l in names:
    if l.startswith('names'):
        keep = True
    if keep:
        yaml.append(l)
(dst / 'data.yaml').write_text('\n'.join(yaml) + '\n')
(dst / 'subset.txt').write_text('\n'.join(sub) + '\n')
print(f'{len(sub)} images -> {dst}')
