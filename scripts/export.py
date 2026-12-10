"""Exporta o modelo para NCNN, o formato que roda no Raspberry Pi 3 (seção 6.2: otimização).

  python scripts/export.py --weights models/best.pt               # gera models/best_ncnn_model/
  python scripts/export.py --weights models/best.pt --half        # FP16

Rode no PC ou no Colab (precisa da Ultralytics), não no Pi 3. Copie a pasta
gerada (models/best_ncnn_model/) para o Pi: lá ela roda só com o pacote ncnn,
sem PyTorch. Sempre rode evaluate.py no Pi com o modelo exportado, para medir
a latência real e conferir que a acurácia não mudou.
"""
from __future__ import annotations

import argparse


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--half", action="store_true", help="FP16")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    path = YOLO(args.weights).export(format="ncnn", imgsz=args.imgsz, half=args.half)
    print(f"\nExportado: {path}")


if __name__ == "__main__":
    main()
