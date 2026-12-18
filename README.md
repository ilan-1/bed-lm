# BED-LM: Byte Encoder-Decoder Language Model

An experiment in replacing an LLM's token embedding layer and LM head with a small **byte encoder** and **byte decoder**,
while the main transformer backbone works over **words**.

```
text ──split on spaces/punctuation──► words ──byte encoder (per word)──► 1 vector per word
     ──causal backbone over words──► state h_t ──byte decoder──► spells word t+1, char by char, then <EOW>
```

- **Tiny vocabulary.** The input and output tables hold about 69 symbols (the characters in the data, plus PAD/BOW/EOW/UNK), not a 50k-token table.
- **Short attention sequences.** The backbone attends over words, which average 3.9 characters here, so its sequence is about 4x shorter than a character-level model's.
- **No tokenizer to train.** A word is a run of letters, one punctuation mark, or a run of newlines, each keeping at most one trailing space.

## Code

| File | What it is |
|---|---|
| `bedlm.py` | Word splitter, `BEDLM` model (encoder → backbone → decoder), `CharLM` baseline (also used for BPE) |
| `train.py` | Time-budgeted training plus evaluation in bits per character. Downloads Tiny Shakespeare on first run |
| `results/` | Training logs and JSON curves and samples for each run |

```bash
pip install -r requirements.txt
python train.py --model bed  --minutes 12   # BED-LM
python train.py --model char --minutes 12   # character-level baseline
python train.py --model bpe  --minutes 12   # byte-level BPE baseline (1024 vocab)
```

## First results (Tiny Shakespeare, CPU only, 12 minutes per model)

All three models share the same backbone: 4 layers, d=256, 4 heads, about 250 characters of context.
The metric is bits per character on held-out text, which compares fairly across tokenizations. Lower is better.

| Model | Params | Backbone positions | Steps | Chars/sec | Val bits/char |
|---|---|---|---|---|---|
| Char-level transformer | 3.26M | 256 chars | 767 | 8.7k | 2.88 |
| **BED-LM** (1-layer encoder, 2-layer decoder, d_byte=128) | 3.86M | 64 words | 972 | 10.8k | 2.46 |
| BPE transformer (byte-level BPE, 1024 vocab, 2.26 chars/token) | 3.71M | 113 tokens | 1889 | 23.2k | **2.25** |

**Findings**

- BED-LM clearly beats a character-level model in the same time. Moving the backbone from characters to words works as intended.
- BED-LM does **not** beat BPE yet. It processes about half as much text per second, and it is also behind BPE at the same amount of text seen (2.48 vs 2.30 at about 6.5M characters).
- The BPE model stopped improving on held-out text after about 9 minutes, while its training loss kept falling (train 1.63, val 2.25). It is overfitting a 1.1M-character dataset. BED-LM had not yet reached that point.
- The BPE run shared the CPU with a few short jobs for part of its time, so its true throughput is somewhat higher than shown.

**Why BED-LM is slower and what to try next**

1. **Padding waste.** Every word is padded to 12 bytes, but the average is 3.9, so about 2/3 of encoder and decoder compute is spent on padding. Packing words into a flat byte stream with block-diagonal masks, as HAT does, should roughly double throughput.
2. **More data and longer runs.** At this scale BPE overfits. A larger corpus is needed to see whether BED-LM's advantages (no fixed vocabulary, robustness to spelling) show up.
3. **Balance capacity.** Move parameters from the byte encoder/decoder into the backbone, or compare at matched FLOPs.
4. **Tie in prior work.** Compare with [HAT](https://arxiv.org/abs/2501.10322) (closest design), [SpaceByte](https://arxiv.org/abs/2404.14408), [H-Net](https://arxiv.org/abs/2507.07955) and BLT.

## Samples after 12 minutes (prompt: `ROMEO:\nWhat light through yonder window `)

BED-LM:
```
huther as this citizens groan.
For purtages thou is the cannamentior: Romeo, friend yet,
I will spare, my should, name man thy fall dold King.
```

BPE:
```
illains,
Which, doth not so full of strength,
Dil'd from thyself, power rime of heart,
```

Char-level:
```
hutheers:
Fith prosich austig the shatt way to a sull'd of ith
What hin a guciced on waith for lind yeu,
```
