"""使用已训练的 TextCNN 为以空格分词的文本分类。"""

import argparse
import math
import pickle
from functools import lru_cache
from pathlib import Path


def best_checkpoint(directory=Path("check_point")):
    candidates = []
    for path in directory.glob("textcnn_model_*.pth"):
        try:
            loss = float(path.stem[len("textcnn_model_"):])
        except ValueError:
            continue
        if path.is_file() and math.isfinite(loss):
            candidates.append((loss, path))
    if not candidates:
        raise FileNotFoundError(f"{directory} 中没有模型，请先运行 train_textcnn.py 或用 --checkpoint 指定文件。")
    return min(candidates)[1]


class _TrainingUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # 直接运行训练脚本时，pickle 会把模型类记录为 __main__.TextCNNModel。
        if (module, name) == ("__main__", "TextCNNModel"):
            from train_textcnn import TextCNNModel

            return TextCNNModel
        return super().find_class(module, name)


class _CheckpointPickle:
    Unpickler = _TrainingUnpickler
    load = staticmethod(pickle.load)


@lru_cache(maxsize=1)
def _load_model(path):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 完整模型使用 pickle 反序列化，只应加载来自可信来源的检查点。
    model = torch.load(path, map_location=device, weights_only=False, pickle_module=_CheckpointPickle)
    return model.eval(), device


def predict(text, checkpoint=None):
    """输入以空格分隔的词，返回类别名称。可传入可信的完整模型文件。"""
    path = best_checkpoint() if checkpoint is None else Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"找不到检查点 {path}")
    import torch
    from train_textcnn import labels, tokenize_textCNN

    model, device = _load_model(path.resolve())
    ids = torch.tensor([tokenize_textCNN(text)], device=device)
    with torch.no_grad():
        return labels[model(ids).argmax(dim=1).item()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="已用空格分词的文本，用引号括起来；省略时运行内置示例。")
    parser.add_argument("--checkpoint", type=Path, help="可信的完整模型文件，默认选择验证损失最低的检查点。")
    args = parser.parse_args()
    # 测试样例
    test_samples = [
        "中国 队 赢得 比赛",           # 期望体育
        "电影 票房 创新 高",           # 娱乐
        "智能 门锁 安装 方便",         # 家居
        "在线 教育 平台 用户 增长",    # 教育
        "全国 人大 审议 法案",         # 时政
        "王者 荣耀 新 英雄",           # 游戏
        "志愿者 帮助 老人",            # 社会
        "华为 发布 折叠 屏",           # 科技
        "A股 指数 高开",               # 股票
        "央行 下调 存款 准备金率"      # 财经
    ]
    samples = test_samples if args.text is None else [args.text]

    try:
        path = args.checkpoint if args.checkpoint is not None else best_checkpoint()
        for text in samples:
            print(f"文本: {text}\n预测类别: {predict(text, path)}\n")
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
