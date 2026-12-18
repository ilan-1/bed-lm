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
| `packed.py` | `PackedBEDLM`: the same model with **no padding**. Bytes of all words sit in one flat stream, and attention runs only between bytes of the same word |
| `bedlm.py` | Word splitter, `BEDLM` model (padded reference version) (encoder → backbone → decoder), `CharLM` baseline (also used for BPE) |
| `train.py` | Time-budgeted training plus evaluation in bits per character. Downloads Tiny Shakespeare on first run |
| `results/` | Training logs and JSON curves and samples for each run |

```bash
pip install -r requirements.txt
python train.py --model bedp --minutes 12   # BED-LM, padding-free (recommended)
python train.py --model bed  --minutes 12   # BED-LM, padded reference version
python train.py --model char --minutes 12   # character-level baseline
python train.py --model bpe  --minutes 12   # byte-level BPE baseline (1024 vocab)
```

## First results (Tiny Shakespeare, CPU only, 12 minutes per model)

All three models share the same backbone: 4 layers, d=256, 4 heads, about 250 characters of context.
The metric is bits per character on held-out text, which compares fairly across tokenizations. Lower is better.

| Model | Params | Backbone positions | Steps | Chars/sec | Val bits/char |
|---|---|---|---|---|---|
| Char-level transformer | 3.26M | 256 chars | 767 | 8.7k | 2.88 |
| BED-LM, padded (1-layer encoder, 2-layer decoder, d_byte=128) | 3.86M | 64 words | 972 | 10.8k | 2.46 |
| **BED-LM, padding-free** (same weights layout, `packed.py`) | 3.86M | 64 words | 1119 | 12.5k | 2.40 |
| BPE transformer (byte-level BPE, 1024 vocab, 2.26 chars/token) | 3.71M | 113 tokens | 1889 | 23.2k | **2.25** |

**Findings**

- BED-LM clearly beats a character-level model in the same time. Moving the backbone from characters to words works as intended.
- BED-LM does **not** beat BPE yet. It processes about half as much text per second, and it is also behind BPE at the same amount of text seen (2.48 vs 2.30 at about 6.5M characters).
- The BPE model stopped improving on held-out text after about 9 minutes, while its training loss kept falling (train 1.63, val 2.25). It is overfitting a 1.1M-character dataset. BED-LM had not yet reached that point.
- The BPE run shared the CPU with a few short jobs for part of its time, so its true throughput is somewhat higher than shown.

**Removing padding**

`packed.py` gives exactly the same loss as the padded model with the same weights (verified to all printed digits), but it never computes on PAD slots.
On CPU it was only about 15% faster in training, because the sparse per-word attention spends about 20% of its time on gather and scatter operations (`index_put` in the backward pass).
On a GPU, FlashAttention's variable-length kernel or FlexAttention with a document mask would remove that overhead.

**Why BED-LM still trails BPE at this size.** Per word, BPE runs its backbone on about 1.7 tokens. BED-LM runs its backbone once per word (cheaper), but it adds 3 byte-level layers over about 10 byte positions.
At d=256 those byte layers cost as much as the backbone itself, so BED-LM uses about 1.45x the FLOPs per word.
In a real LLM (backbone d≈4096, 32+ layers), the same small byte encoder and decoder would be a tiny fraction of the compute, and the 1.7x shorter backbone sequence would become the dominant effect.
Testing that claim needs a bigger backbone and a GPU.

**What to try next**

1. **Scale the backbone and keep the byte modules small.** This is the regime where the idea should pay off.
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
