import random
import re

# 同义词词典（可自行扩充）
synonyms = {
    '中国': ['我国', '中国', '中华'],
    '队': ['队伍', '团队', '战队'],
    '赢得': ['获得', '取得', '拿下', '夺取'],
    '比赛': ['赛事', '竞赛', '对决', '较量'],
    '电影': ['影片', '电影', '大片', '影视'],
    '票房': ['票房', '卖座', '收入'],
    '创新高': ['破纪录', '创纪录', '刷新纪录', '创历史新高'],
    '智能': ['智慧', '智能', '智联'],
    '门锁': ['门锁', '智能锁', '电子锁'],
    '安装': ['装设', '加装', '配置'],
    '方便': ['便捷', '便利', '省事'],
    '在线': ['线上', '网络', '互联网'],
    '教育': ['教育', '教学', '培训'],
    '平台': ['平台', '系统', '门户'],
    '用户': ['用户', '使用者', '客户'],
    '增长': ['上升', '增加', '提升', '提高'],
    '审议': ['审议', '讨论', '审查'],
    '法案': ['法案', '法律草案', '立法案'],
    '英雄': ['英雄', '角色', '人物'],
    '游戏': ['游戏', '电子游戏', '手游'],
    '志愿者': ['志愿者', '义工', '志愿人员'],
    '帮助': ['协助', '帮助', '援助', '支援'],
    '发布': ['发布', '推出', '发表', '公布'],
    '折叠屏': ['折叠屏', '可折叠屏幕', '折叠手机'],
    '股票': ['股票', 'A股', '股市'],
    '央行': ['央行', '中央银行', '人民银行'],
    '下调': ['调低', '下调', '降低'],
    '存款准备金率': ['存款准备金率', '法定存款准备金率', '存准率'],
}

def random_synonym_replace(text, p=0.3):
    """以概率p替换句子中的词语"""
    words = text.split()
    new_words = []
    for w in words:
        if w in synonyms and random.random() < p:
            new_words.append(random.choice(synonyms[w]))
        else:
            new_words.append(w)
    return ' '.join(new_words)

def swap_adjacent_words(text, p=0.1):
    """随机交换相邻两个词"""
    words = text.split()
    if len(words) < 2:
        return text
    new_words = words[:]
    for i in range(len(new_words)-1):
        if random.random() < p:
            new_words[i], new_words[i+1] = new_words[i+1], new_words[i]
    return ' '.join(new_words)

def augment_line(line, num_variants=3):
    """对一行数据生成num_variants个变体"""
    line = line.strip()
    if not line or '\t' not in line:
        return []
    label, text = line.split('\t', 1)
    variants = set()
    for _ in range(num_variants * 2):  # 尝试生成足够数量
        new_text = text
        new_text = random_synonym_replace(new_text, p=0.4)
        new_text = swap_adjacent_words(new_text, p=0.1)
        if new_text != text and new_text not in variants:
            variants.add(new_text)
        if len(variants) >= num_variants:
            break
    return [f"{label}\t{var}" for var in variants]

def augment_file(input_file, output_file, target_multiplier=2):
    """扩充文件，使总行数变为原来的 target_multiplier 倍"""
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]
    new_lines = lines[:]  # 保留原数据
    for line in lines:
        num_new = target_multiplier - 1  # 每条原数据需要额外生成的变体数
        augs = augment_line(line, num_variants=num_new)
        new_lines.extend(augs)
    # 去重并保留顺序
    seen = set()
    unique = []
    for l in new_lines:
        if l not in seen:
            seen.add(l)
            unique.append(l)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(unique))
    print(f"{input_file} 扩充完成，原 {len(lines)} 条 → {len(unique)} 条")

if __name__ == '__main__':
    # 将训练集和验证集各扩充到原来的 5 倍（可根据需要调整倍数）
    augment_file('train.txt', 'train_aug.txt', target_multiplier=5)
    augment_file('dev.txt', 'dev_aug.txt', target_multiplier=3)
    print("数据扩充完成，生成 train_aug.txt 和 dev_aug.txt")