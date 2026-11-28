import pickle
import numpy as np

# 1. 加载词表
print("加载 vocab.pkl ...")
with open('vocab.pkl', 'rb') as f:
    word_to_id = pickle.load(f)

vocab_size = len(word_to_id)
embed_dim = 300

# 2. 初始化 embedding 矩阵
embeddings = np.random.uniform(-0.25, 0.25, (vocab_size, embed_dim)).astype(np.float32)
embeddings[0] = 0.0   # PAD 的向量全为 0

# 3. 加载预训练词向量文件 sgns.sogou.char
print("加载 sgns.sogou.char ...")
pretrained = {}
with open('sgns.sogou.char', 'r', encoding='utf-8') as f:
    # 跳过第一行（如果是 "词汇数 维度" 的格式）
    first_line = f.readline().strip()
    if len(first_line.split()) != 2:
        f.seek(0)   # 如果不是，回到开头重新读

    for line_num, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != embed_dim + 1:
            continue
        word = parts[0]
        vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
        pretrained[word] = vec
        if line_num % 100000 == 0:
            print(f"已加载 {line_num} 行")

print(f"预训练词向量总数: {len(pretrained)}")

# 4. 填充 embedding 矩阵
hit = 0
for word, idx in word_to_id.items():
    if word in pretrained:
        embeddings[idx] = pretrained[word]
        hit += 1
    elif word.lower() in pretrained:
        embeddings[idx] = pretrained[word.lower()]
        hit += 1

print(f"命中词数: {hit} / {vocab_size}, 命中率: {hit/vocab_size:.2%}")

# 5. 保存为 npz 文件
np.savez('embedding_SougouNews.npz', embeddings=embeddings)
print("已保存 embedding_SougouNews.npz")