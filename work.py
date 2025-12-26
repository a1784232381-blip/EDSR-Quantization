# Exercise 2.2 demo: sliding-window data loader behavior with different max_length and stride
# This code is self-contained and does not require external libraries.
# It simulates tokenization by splitting on spaces and mapping unique tokens to integer ids.

def tokenize(text):
    words = text.strip().split()
    vocab = {}
    ids = []
    next_id = 1
    for w in words:
        if w not in vocab:
            vocab[w] = next_id
            next_id += 1
        ids.append(vocab[w])
    return words, ids, vocab

def sliding_windows(ids, max_length, stride, drop_last=False):
    windows = []
    start = 0
    n = len(ids)
    while start < n:
        end = start + max_length
        window = ids[start:end]
        if len(window) < max_length and drop_last:
            break
        windows.append((start, end, window))
        if end >= n:
            break
        start += stride
    return windows

# Example text (you can replace this with any token sequence or real tokenizer output)
text = "This is a sample sequence to demonstrate how the data loader chunks the tokens for training"
words, ids, vocab = tokenize(text)

print("原始词列表 (words):")
print(words)
print("\n对应的 token ids:")
print(ids)
print("\n词->id 词表映射 (vocab):")
print(vocab)

# Case A: max_length=2, stride=2
max_len_A = 2
stride_A = 2
windows_A = sliding_windows(ids, max_len_A, stride_A, drop_last=False)
print(f"\n\nCase A: max_length={max_len_A}, stride={stride_A}, drop_last=False")
for s,e,win in windows_A:
    print(f"start={s}, end={e}, window_ids={win}")

# Case B: max_length=8, stride=2
max_len_B = 8
stride_B = 2
windows_B = sliding_windows(ids, max_len_B, stride_B, drop_last=False)
print(f"\n\nCase B: max_length={max_len_B}, stride={stride_B}, drop_last=False")
for s,e,win in windows_B:
    print(f"start={s}, end={e}, window_ids={win}")

# Also show windows with drop_last=True (common to ensure fixed-size batches)
print("\n\nCase B with drop_last=True (会丢弃最后不满 max_length 的窗口):")
windows_B_drop = sliding_windows(ids, max_len_B, stride_B, drop_last=True)
for s,e,win in windows_B_drop:
    print(f"start={s}, end={e}, window_ids={win}")

# For clarity, also reconstruct windows back to words for one case
print("\n\n将 Case B 的部分窗口还原为词 (示例):")
for s,e,win in windows_B[:4]:  # show first 4 windows
    window_words = words[s:e]
    print(f"start={s}, end={e}, words={window_words}")
