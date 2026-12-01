"""命令行入口。

用法:
  python -m taxonomy.cli generate --data-dir data --n-images 240000
  python -m taxonomy.cli run --data-dir data --out-dir outputs
  python -m taxonomy.cli run --quick          # 小规模冒烟 (2 万张, 少训练轮数)
"""
from __future__ import annotations

import argparse

from . import synthetic
from .pipeline import run
from .train import TrainConfig


def main() -> None:
    ap = argparse.ArgumentParser(description="类目改版标注转换与模型比较工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="只生成仿真数据")
    p_gen.add_argument("--data-dir", default="data")
    p_gen.add_argument("--n-images", type=int, default=240_000)

    p_run = sub.add_parser("run", help="跑完整流水线")
    p_run.add_argument("--data-dir", default="data")
    p_run.add_argument("--out-dir", default="outputs")
    p_run.add_argument("--n-images", type=int, default=240_000)
    p_run.add_argument("--no-regenerate", action="store_true",
                       help="复用 data-dir 里已有的仿真数据")
    p_run.add_argument("--quick", action="store_true",
                       help="冒烟模式: 2 万张 + 6 轮训练")
    p_run.add_argument("--threshold", type=float, default=0.85)

    args = ap.parse_args()

    if args.cmd == "generate":
        synthetic.generate(args.data_dir, n_images=args.n_images)
        print(f"仿真数据已生成到 {args.data_dir}")
        return

    if args.quick:
        cfg = TrainConfig(epochs=6, batch_size=512)
        n_images = 20_000
    else:
        cfg = TrainConfig()
        n_images = args.n_images

    run(args.data_dir, args.out_dir, n_images=n_images,
        regenerate=not args.no_regenerate, cfg=cfg,
        threshold=args.threshold)


if __name__ == "__main__":
    main()
