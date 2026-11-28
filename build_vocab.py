import pickle
from collections import Counter

def build_vocab(corpus_files, min_freq=1, max_size=None):
    print(f"统计文件: {corpus_files}")
    counter = Counter()
    for file in corpus_files:
        print(f"处理 {file}...")
        with open(file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) != 2:
                    continue
                text = parts[1]
                words = text.split()
                counter.update(words)
    print(f"原始词数: {len(counter)}")
    # 过滤低频
    if min_freq > 1:
        counter = {w: c for w, c in counter.items() if c >= min_freq}
        print(f"过滤后词数: {len(counter)}")
    # 排序
    vocab_items = sorted(counter.items(), key=lambda x: x[1], reverse=True)
    if max_size:
        vocab_items = vocab_items[:max_size]
    # 构建词表
    word_to_id = {'PAD': 0, 'UNK': 1}
    for word, _ in vocab_items:
        if word not in word_to_id:
            word_to_id[word] = len(word_to_id)
    # 保存
    with open('vocab.pkl', 'wb') as f:
        pickle.dump(word_to_id, f)
    print(f"词表大小: {len(word_to_id)}")

if __name__ == '__main__':
    build_vocab(['train.txt', 'dev.txt'], min_freq=1)