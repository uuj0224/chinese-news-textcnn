# 中文新闻文本分类（TextCNN）

使用 PyTorch 训练 TextCNN，输入一条已分词的中文文本，输出体育、娱乐、家居、教育、时政、游戏、社会、科技、股票、财经十个类别之一。

## 准备环境

在项目根目录打开 PowerShell，创建虚拟环境并安装依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

下面的命令使用同一个虚拟环境。脚本按当前工作目录查找数据文件，请在项目根目录执行。

## 准备本地输入

| 文件 | 内容 |
| --- | --- |
| `train.txt` | UTF-8 编码的训练集，每行一条样本，无表头 |
| `dev.txt` | 与训练集格式相同的验证集 |
| `sgns.sogou.char` | UTF-8 文本格式的搜狗预训练词向量，每行一个词和 300 个浮点数，以空白分隔，可含“词数 维度”首行 |

训练集和验证集每行由类别名称、一个 Tab 制表符和已用空格分隔的词组成。以下两行是格式示例。

```text
体育	球队 赢得 决赛
科技	新型 芯片 发布
```

文本最多保留前 32 个词，短句补零，词表以外的词使用 `UNK` 编码。训练和预测时应采用相同的分词方式。

## 训练

```powershell
.\.venv\Scripts\python.exe build_vocab.py
.\.venv\Scripts\python.exe build_embedding.py
.\.venv\Scripts\python.exe train_textcnn.py
```

1. `build_vocab.py` 默认统计 `train.txt` 和 `dev.txt`，生成 `vocab.pkl`。如需将验证集与词表拟合过程隔离，可将脚本末尾的输入列表改为 `['train.txt']`。
2. `build_embedding.py` 根据词表生成 `embedding_SougouNews.npz`。它会将预训练词向量加载到内存，未命中的词保留随机初始值。
3. `train_textcnn.py` 自动选用可用的 CUDA 设备或 CPU。训练最多 3 轮，从第一个批次开始每 100 个批次评估一次，每当验证损失降低，就在 `check_point/` 下保存一个以损失值命名的模型。训练和验证的损失、准确率会写入 `log/`。

## 预测

在项目根目录保留与模型配套的 `vocab.pkl`。`predict.py` 默认在 `check_point/` 的 `textcnn_model_*.pth` 文件中选择文件名所示验证损失最低的一份。若目录中混有多次训练的结果，可用 `--checkpoint` 指定与当前词表对应的模型。只加载自己训练或来源可信的模型和词表，这些文件使用 Python 对象反序列化。

```powershell
.\.venv\Scripts\python.exe predict.py
.\.venv\Scripts\python.exe predict.py "球队 赢得 决赛"
.\.venv\Scripts\python.exe predict.py --checkpoint "check_point/textcnn_model_0.3687.pth" "球队 赢得 决赛"
```

第一条命令运行内置样例。后两条命令预测引号中的已分词文本。使用第三条命令时，请将示例路径替换为实际的检查点路径。

## 可选的数据增强

```powershell
.\.venv\Scripts\python.exe augment_data.py
```

`augment_data.py` 通过同义词替换和相邻词交换生成 `train_aug.txt` 与 `dev_aug.txt`。结果会去重，实际样本数取决于能产生多少种不同的改写。构词表和训练默认仍读取原始文件。要使用增强训练集，可将两个脚本中的训练集输入改为 `train_aug.txt`，验证仍使用原始 `dev.txt`。
