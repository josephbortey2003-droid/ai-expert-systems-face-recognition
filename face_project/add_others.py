"""Turn the one-class dataset (Joseph_Bortey) into two classes: 0 Joseph_Bortey, 1 Other_Person.

1. Existing dataset images: every face YuNet finds that is NOT Joseph's box (IoU < 0.2) and clearly does
   not look like Joseph (SFace score < 0.25 vs his reference gallery) gets a class-1 box.
   A face that might be Joseph (score 0.25..) without his box is reported, and the image is listed for removal.
2. Harvest extra frames from the source videos where ONLY other people appear (all faces score < 0.25):
   those frames are added with class-1 boxes (no Joseph box needed because he is not in them).
Writes to dataset2/ (dataset/ is left untouched). Use review_sheets2.py to check every box.
"""
import json, random, shutil, hashlib, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from prepare_dataset import Faces, tight_box, video_frames, resize, sharpness, dhash, IMG_EXT, VID_EXT, MIN_FACE

random.seed(7)
HERE = Path(__file__).parent
SRC, OUT = HERE / "dataset", HERE / "dataset2"
VIDEOS = Path(r"C:\Users\joea7\Downloads\Harry\face_videos")
REFS = [VIDEOS / "IMG_20251211_201003_360.jpg", VIDEOS / "IMG_20251211_201016_175.jpg", VIDEOS / "IMG-20260329-WA0015.jpg"]
NOT_ME, HARVEST_CAP = 0.25, 260

F = Faces()
gal = []
for r in REFS:
    im = resize(cv2.imread(str(r))); fs = F.detect(im)
    gal.append(F.embed(im, max(fs, key=lambda f: f[2] * f[3])))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u else 0


def yolo(box, W, H, c):
    x0, y0, x1, y1 = box
    return f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


# grow the gallery with Joseph's own labelled faces (makes "is this Joseph?" much more reliable)
if OUT.exists():
    shutil.rmtree(OUT)
mine_boxes = {}
for sp in ("train", "val"):
    for p in sorted((SRC / "images" / sp).glob("*.jpg")):
        im = cv2.imread(str(p)); H, W = im.shape[:2]
        lab = SRC / "labels" / sp / (p.stem + ".txt")
        boxes = []
        for ln in (lab.read_text().split("\n") if lab.exists() else []):
            if ln.strip():
                _, cx, cy, bw, bh = map(float, ln.split())
                boxes.append(((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H))
        mine_boxes[(sp, p.name)] = boxes
gal = np.array(gal)
sample = random.sample(list(mine_boxes.items()), min(120, len(mine_boxes)))
for (sp, name), boxes in sample:
    if not boxes:
        continue
    im = cv2.imread(str(SRC / "images" / sp / name)); H, W = im.shape[:2]
    for f in F.detect(im):
        b = tight_box(f, W, H)
        if iou(b, boxes[0]) > 0.5 and min(f[2], f[3]) >= MIN_FACE:
            gal = np.vstack([gal, F.embed(im, f)]); break
print("gallery size", len(gal))


def me_score(e):
    return float(np.sort(gal @ e)[-5:].mean())


stats = {"others_in_existing": 0, "images_with_others": 0, "suspect": [], "harvested_frames": 0, "harvested_faces": 0}
for sp in ("train", "val"):
    (OUT / "images" / sp).mkdir(parents=True); (OUT / "labels" / sp).mkdir(parents=True)

# ---- 1. existing images
for (sp, name), boxes in mine_boxes.items():
    p = SRC / "images" / sp / name
    im = cv2.imread(str(p)); H, W = im.shape[:2]
    lines = [yolo(b, W, H, 0) for b in boxes]
    extra = 0; suspect = False
    for f in F.detect(im):
        if min(f[2], f[3]) < 28:
            continue
        b = tight_box(f, W, H)
        if any(iou(b, m) > 0.2 for m in boxes):
            continue
        s = me_score(F.embed(im, f))
        if s >= NOT_ME:
            suspect = True; continue
        lines.append(yolo(b, W, H, 1)); extra += 1
    if suspect:
        stats["suspect"].append(f"{sp}/{name}")
    shutil.copy2(p, OUT / "images" / sp / name)
    (OUT / "labels" / sp / (p.stem + ".txt")).write_text("\n".join(lines))
    if extra:
        stats["others_in_existing"] += extra; stats["images_with_others"] += 1

# ---- 2. harvest other-people-only frames from the source videos (train split; val gets every 5th)
vids = sorted(p for p in VIDEOS.rglob("*") if p.suffix.lower() in VID_EXT)
cands = []
for v in vids:
    seen = []
    for i, fr in video_frames(v):
        fr = resize(fr)
        if sharpness(fr) < 15:
            continue
        h = dhash(fr)
        if any((h != s).sum() <= 6 for s in seen[-40:]):
            continue
        seen.append(h)
        H, W = fr.shape[:2]
        fs = [f for f in F.detect(fr) if min(f[2], f[3]) >= 32]
        if not fs:
            continue
        sc = [me_score(F.embed(fr, f)) for f in fs]
        if max(sc) >= NOT_ME:          # Joseph (or maybe Joseph) is in the frame -> skip
            continue
        cands.append((v.stem[:24], i, fr, [tight_box(f, W, H) for f in fs]))
    print(f"  harvest {v.name}: candidates so far {len(cands)}", flush=True)
random.shuffle(cands)
for k, (stem, i, fr, bxs) in enumerate(cands[:HARVEST_CAP]):
    sp = "val" if k % 5 == 0 else "train"
    H, W = fr.shape[:2]
    nm = f"other_{stem}_f{i}_{hashlib.md5(f'{stem}{i}'.encode()).hexdigest()[:6]}"
    cv2.imwrite(str(OUT / "images" / sp / (nm + ".jpg")), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (OUT / "labels" / sp / (nm + ".txt")).write_text("\n".join(yolo(b, W, H, 1) for b in bxs))
    stats["harvested_frames"] += 1; stats["harvested_faces"] += len(bxs)

(OUT / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: Joseph_Bortey\n  1: Other_Person\n")
stats["suspect_count"] = len(stats["suspect"])
json.dump(stats, open(OUT / "others_report.json", "w"), indent=1)
print(json.dumps({k: v for k, v in stats.items() if k != "suspect"}, indent=1))
