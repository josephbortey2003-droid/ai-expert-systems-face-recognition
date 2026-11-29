"""Add diverse Other_Person faces from WIDER FACE (val split) to dataset2.

Keeps an image only if: 1-4 ground-truth faces, every face >= 40 px wide, not marked invalid, no heavy blur
or heavy occlusion, AND YuNet finds exactly those faces (IoU >= 0.3 each), so no face in the image is unlabelled.
Boxes use the same tight_box() style as the rest of the dataset (forehead to chin).
Sampled evenly across WIDER's 61 event categories. ~80% train / 20% val.
"""
import random, sys, shutil
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).parent))
from prepare_dataset import Faces, tight_box, resize

random.seed(11)
W_ROOT = Path(r"C:\Users\joea7\Downloads\Harry\wider_face")
GT = W_ROOT / "wider_face_split" / "wider_face_val_bbx_gt.txt"
OUT = Path(__file__).parent / "dataset2"
TARGET = 450

lines = GT.read_text().split("\n"); i = 0; recs = []
while i < len(lines) and lines[i].strip():
    name = lines[i].strip(); n = int(lines[i + 1]); boxes = []
    for k in range(max(n, 1)):
        v = list(map(int, lines[i + 2 + k].split()[:10]))
        boxes.append(v)
    i += 2 + max(n, 1)
    if not (1 <= n <= 4):
        continue
    ok = all(b[2] >= 40 and b[3] >= 40 and b[7] == 0 and b[3 + 1] < 2 and b[8] < 2 for b in boxes)  # w,h>=40, invalid=0, blur<2, occlusion<2
    if ok:
        recs.append((name, [(b[0], b[1], b[0] + b[2], b[1] + b[3]) for b in boxes]))
by_ev = {}
for r in recs:
    by_ev.setdefault(r[0].split("/")[0], []).append(r)
for v in by_ev.values():
    random.shuffle(v)
print("candidates", len(recs), "events", len(by_ev))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); x = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - x
    return x / u if u else 0


F = Faces(); kept = 0; faces = 0; tried = 0
order = []
while any(by_ev.values()):                       # round-robin over events for variety
    for ev in sorted(by_ev):
        if by_ev[ev]:
            order.append(by_ev[ev].pop())
for name, gts in order:
    if kept >= TARGET:
        break
    tried += 1
    im0 = cv2.imread(str(W_ROOT / "WIDER_val" / "images" / name))
    if im0 is None:
        continue
    H0, W0 = im0.shape[:2]; im = resize(im0); s = im.shape[1] / W0; H, W = im.shape[:2]
    gts = [tuple(v * s for v in g) for g in gts]
    dets = [f for f in F.detect(im) if min(f[2], f[3]) >= 24]
    if len(dets) != len(gts):
        continue
    raw = [(f[0], f[1], f[0] + f[2], f[1] + f[3]) for f in dets]
    if not all(max(iou(g, r) for r in raw) >= 0.3 for g in gts):
        continue
    sp = "val" if kept % 5 == 0 else "train"
    stem = "wider_" + Path(name).stem
    cv2.imwrite(str(OUT / "images" / sp / (stem + ".jpg")), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    lab = []
    for f in dets:
        x0, y0, x1, y1 = tight_box(f, W, H)
        lab.append(f"1 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    (OUT / "labels" / sp / (stem + ".txt")).write_text("\n".join(lab))
    kept += 1; faces += len(dets)
print(f"tried {tried}, kept {kept} images with {faces} faces")
