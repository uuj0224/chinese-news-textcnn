import os
import time
import pickle
from datetime import timedelta

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn import metrics
from tensorboardX import SummaryWriter

# -------------------- 设置随机种子 --------------------
def setSeed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

setSeed(seed=1)

# -------------------- 标签映射 --------------------
labels = ['体育', '娱乐', '家居', '教育', '时政', '游戏', '社会', '科技', '股票', '财经']
LABEL2ID = {x: i for i, x in enumerate(labels)}

# -------------------- 加载词表（全局变量） --------------------
print("正在加载 vocab.pkl ...")
try:
    with open('vocab.pkl', 'rb') as f:
        word_to_id = pickle.load(f)
    print(f"词表大小: {len(word_to_id)}")
except FileNotFoundError:
    print("错误：找不到 vocab.pkl 文件，请先运行 build_vocab.py 生成词表。")
    exit(1)

# -------------------- 分词函数 --------------------
def tokenize_textCNN(s):
    max_size = 32
    words = s.split()[:max_size]                # 按空格分词，截断
    ids = [word_to_id.get(w, word_to_id["UNK"]) for w in words]
    ids += [0] * (max_size - len(ids))          # 补0至固定长度
    return ids

# -------------------- 数据集类 --------------------
class MyData(Dataset):
    def __init__(self, tokenize_fun, filename):
        self.filename = filename
        self.tokenize_function = tokenize_fun
        print(f"Loading dataset {self.filename}...")
        self.data, self.labels = self.load_data()
        if len(self.data) == 0:
            raise ValueError(f"数据集 {filename} 没有有效样本，请检查文件格式（要求：标签\\t文本）")

    def load_data(self):
        labels = []
        data = []
        line_num = 0
        with open(self.filename, mode='r', encoding='utf-8') as f:
            for line in f:
                line_num += 1
                line = line.strip()
                if not line:
                    continue
                fields = line.split('\t')
                if len(fields) != 2:
                    print(f"警告: {self.filename} 第{line_num}行格式错误（应为标签\\t文本），已跳过")
                    continue
                label, text = fields[0], fields[1]
                if label not in LABEL2ID:
                    print(f"警告: {self.filename} 第{line_num}行标签 '{label}' 不在预定义标签中，已跳过")
                    continue
                try:
                    token_ids = self.tokenize_function(text)
                except Exception as e:
                    print(f"警告: {self.filename} 第{line_num}行分词失败: {e}，已跳过")
                    continue
                labels.append(LABEL2ID[label])
                data.append(token_ids)

        print(f"成功加载 {len(data)} 个样本")
        return torch.tensor(data, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index], self.labels[index]

# -------------------- 数据加载器 --------------------
def getDataLoader(train_dataset, dev_dataset, batch_size=128):
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    dev_dataloader = DataLoader(
        dataset=dev_dataset,
        batch_size=batch_size,
        shuffle=False
    )
    return train_dataloader, dev_dataloader

# -------------------- 评估函数 --------------------
def evaluate(model, device, dataload, postProc=None):
    model.eval()
    loss_total = 0
    predict_all = np.array([], dtype=int)
    labels_all = np.array([], dtype=int)
    with torch.no_grad():
        for texts, labels in dataload:
            outputs = model(texts.to(device))
            if postProc:
                outputs = postProc(outputs)
            loss = F.cross_entropy(outputs, labels.to(device))
            loss_total += loss.item()
            labels = labels.cpu().numpy()
            predict = torch.max(outputs.data, 1)[1].cpu().numpy()
            labels_all = np.append(labels_all, labels)
            predict_all = np.append(predict_all, predict)
    acc = metrics.accuracy_score(labels_all, predict_all)
    model.train()
    return acc, loss_total / len(dataload), (labels_all, predict_all)

# -------------------- 辅助函数：计时 --------------------
def get_time_diff(start_time):
    end_time = time.time()
    time_diff = end_time - start_time
    return timedelta(seconds=int(round(time_diff)))

# -------------------- TextCNN模型 --------------------
class TextCNNModel(nn.Module):
    def __init__(self, embedding_file='embedding_SougouNews.npz'):
        super(TextCNNModel, self).__init__()
        # 加载预训练词向量
        try:
            embedding_pretrained = torch.tensor(
                np.load(embedding_file)["embeddings"].astype('float32')
            )
        except FileNotFoundError:
            print(f"错误：找不到 {embedding_file}，请先运行 build_embedding.py 生成词向量文件。")
            exit(1)
        self.embedding = nn.Embedding.from_pretrained(embedding_pretrained, freeze=False)
        # 三个卷积层：核大小分别为2,3,4，输出通道256
        self.convs = nn.ModuleList(
            [nn.Conv2d(1, 256, (k, 300)) for k in [2, 3, 4]]
        )
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(256 * 3, 10)

    def conv_and_pool(self, x, conv):
        x = conv(x)               # (batch, 1, seq_len, 300) -> (batch, 256, seq_len-k+1, 1)
        x = F.relu(x).squeeze(3)  # (batch, 256, seq_len-k+1)
        x = F.max_pool1d(x, x.size(2)).squeeze(2)  # (batch, 256)
        return x

    def forward(self, x):
        out = self.embedding(x)       # (batch, seq_len, 300)
        out = out.unsqueeze(1)        # (batch, 1, seq_len, 300)
        out = torch.cat([self.conv_and_pool(out, conv) for conv in self.convs], 1)
        out = self.dropout(out)
        out = self.fc(out)
        return out

# -------------------- 训练函数 --------------------
def train(model, device, model_name, lr, train_dataloader, dev_dataloader, postProc=None):
    # 自动创建保存目录
    os.makedirs('check_point', exist_ok=True)
    os.makedirs('log', exist_ok=True)

    start_time = time.time()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    total_batch = 0
    dev_best_loss = float('inf')
    last_improve = 0
    flag = False
    writer = SummaryWriter(log_dir='./log/%s_%s' % (model_name, time.strftime('%m-%d-%H-%M-%S', time.localtime())))
    num_epochs = 3

    for epoch in range(num_epochs):
        print('Epoch [{}/{}]'.format(epoch + 1, num_epochs))
        for i, (texts, labels) in enumerate(train_dataloader):
            outputs = model(texts.to(device))
            if postProc:
                outputs = postProc(outputs)
            model.zero_grad()
            loss = F.cross_entropy(outputs, labels.to(device))
            loss.backward()
            optimizer.step()

            if total_batch % 100 == 0:
                true = labels.cpu()
                predict = torch.max(outputs.data, 1)[1].cpu()
                train_acc = metrics.accuracy_score(true, predict)
                dev_acc, dev_loss, _ = evaluate(model, device, dev_dataloader, postProc)
                if dev_loss < dev_best_loss:
                    dev_best_loss = dev_loss
                    torch.save(model, 'check_point/textcnn_model_%.4f.pth' % dev_loss)
                    improve = '*'
                    last_improve = total_batch
                else:
                    improve = ''
                time_diff = get_time_diff(start_time)
                msg = 'Iter: {0:>4}, Tr-Loss: {1:>4.2f}, Tr-Acc: {2:>6.2%}, Va-Loss: {3:>4.2f}, Va-Acc: {4:>6.2%}, Time: {5} {6}'
                print(msg.format(total_batch, loss.item(), train_acc, dev_loss, dev_acc, time_diff, improve))

                writer.add_scalar("loss/train", loss.item(), total_batch)
                writer.add_scalar("loss/dev", dev_loss, total_batch)
                writer.add_scalar("acc/train", train_acc, total_batch)
                writer.add_scalar("acc/dev", dev_acc, total_batch)

            total_batch += 1
            if total_batch - last_improve > 1000:
                print("No optimization for a long time, auto-stopping...")
                flag = True
                break
        if flag:
            break
    writer.close()

# -------------------- 主流程 --------------------
def trainTextCNN():
    # 检查数据文件是否存在
    for fname in ['train.txt', 'dev.txt']:
        if not os.path.exists(fname):
            print(f"错误：找不到 {fname}，请将数据文件放在当前目录下。")
            return

    # 构建数据集
    train_dataset = MyData(tokenize_fun=tokenize_textCNN, filename='train.txt')
    dev_dataset = MyData(tokenize_fun=tokenize_textCNN, filename='dev.txt')

    # 创建数据加载器
    train_dataloader, dev_dataloader = getDataLoader(train_dataset, dev_dataset, batch_size=128)

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 模型
    model = TextCNNModel().to(device)
    print(model)

    # 训练
    lr = 1e-3
    train(model, device, 'textcnn', lr, train_dataloader, dev_dataloader)

if __name__ == '__main__':
    trainTextCNN()