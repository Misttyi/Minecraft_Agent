"""将团队旧版 64×64 CNN 权重导出为课程 v1.2.0 格式。"""

import argparse
from pathlib import Path
from zipfile import ZipFile

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.target.resolve():
        parser.error("请为课程格式指定单独的输出路径")

    with ZipFile(args.source) as archive:
        members = archive.namelist()
        if not any(name.endswith("/data.pkl") for name in members) or any(
            name.endswith("/constants.pkl") for name in members
        ):
            parser.error("需要框架 torch.save 生成的 state_dict 检查点")
    checkpoint = torch.load(args.source, map_location="cpu", weights_only=True)
    config, state = checkpoint["config"], checkpoint["state_dict"]
    if config.get("arch") != "cnn" or any(
        f"pov.net.7.{parameter}" not in state or f"pov.net.8.{parameter}" in state
        for parameter in ("weight", "bias")
    ):
        parser.error("输入须为团队旧版 CNN 权重")

    # 课程版在 4×4 特征图上加入无参数的恒等池化，线性层随之从第 7 移到第 8。
    for parameter in ("weight", "bias"):
        state[f"pov.net.8.{parameter}"] = state.pop(f"pov.net.7.{parameter}")
    config["pov_size"] = 64
    torch.save(checkpoint, args.target)


if __name__ == "__main__":
    main()
