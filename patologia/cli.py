"""CLI do pipeline de patologias.

    python -m patologia.cli --source imagem.png --out saidas/run
    python -m patologia.cli --source pasta/ --drop-otherwise --device cuda:0

Saídas: annotated/*.png, deteccoes.csv, resumo.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2

from .pipeline import DEFAULT_CLS, DEFAULT_DET, PatologiaPipeline

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main():
    ap = argparse.ArgumentParser(description="Detecção + classificação de patologias")
    ap.add_argument("--source", required=True, help="imagem ou diretório")
    ap.add_argument("--out", default="outputs/patologia", help="diretório de saída")
    ap.add_argument("--det-weights", default=str(DEFAULT_DET))
    ap.add_argument("--cls-weights", default=str(DEFAULT_CLS))
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="0")
    ap.add_argument("--drop-otherwise", action="store_true",
                    help="não reporta objetos classificados como 'otherwise'")
    ap.add_argument("--no-suppress-contain", action="store_true")
    ap.add_argument("--no-annotate", action="store_true")
    args = ap.parse_args()

    src = Path(args.source)
    imgs = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    if not imgs:
        raise SystemExit(f"nenhuma imagem em {src}")

    out = Path(args.out)
    (out / "annotated").mkdir(parents=True, exist_ok=True)

    pipe = PatologiaPipeline(det_weights=args.det_weights, cls_weights=args.cls_weights,
                             device=args.device, conf=args.conf, imgsz=args.imgsz,
                             suppress_contained_boxes=not args.no_suppress_contain)

    rows = []
    summary = {}
    for path in imgs:
        img = cv2.imread(str(path))
        dets = pipe.predict(img)
        if args.drop_otherwise:
            dets = [d for d in dets if d.label != "otherwise"]
        summary[path.name] = len(dets)
        for d in dets:
            x1, y1, x2, y2 = [int(round(v)) for v in d.box]
            rows.append({"image": path.name, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                         "det_conf": round(d.det_conf, 4), "classe": d.label,
                         "cls_conf": round(d.cls_conf, 4)})
        if not args.no_annotate:
            cv2.imwrite(str(out / "annotated" / f"{path.stem}.png"), pipe.annotate(img, dets))

    with open(out / "deteccoes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "x1", "y1", "x2", "y2",
                                          "det_conf", "classe", "cls_conf"])
        w.writeheader()
        w.writerows(rows)
    (out / "resumo.json").write_text(json.dumps(
        {"imagens": len(imgs), "objetos": len(rows),
         "conf": args.conf, "drop_otherwise": args.drop_otherwise,
         "por_imagem": summary}, indent=2))
    print(f"{len(imgs)} imagens | {len(rows)} objetos | saída: {out}")


if __name__ == "__main__":
    main()
