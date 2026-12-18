"""BED-LM prototype: Byte Encoder-Decoder Language Model.

Text -> words (split on spaces/punctuation) -> small byte encoder per word -> one vector per word
-> causal transformer backbone over word vectors -> small byte decoder that spells the NEXT word
byte by byte, conditioned on the backbone state, ending with an end-of-word (EOW) symbol.

A char-level baseline (same backbone, one position per character) is included for comparison.
Metric: bits per character (bpc) on held-out text, so both models are measured in the same unit.
"""
import argparse, json, math, re, time
import torch, torch.nn as nn, torch.nn.functional as F

# ---------------------------------------------------------------- vocabulary & segmentation
PAD, BOW, EOW, UNK = 0, 1, 2, 3
SPECIALS = 4


def build_vocab(text):
    chars = sorted(set(text))
    stoi = {c: i + SPECIALS for i, c in enumerate(chars)}
    return stoi, {i: c for c, i in stoi.items()}


# A "word" = run of letters/digits/apostrophes, or one punctuation mark, or a run of newlines,
# each carrying at most one trailing space. Spaces are thereby absorbed into words.
WORD_RE = re.compile(r"[A-Za-z0-9']+ ?|[^A-Za-z0-9'\s] ?|\n+|[ \t]+")


def split_words(text, max_len):
    out = []
    for w in WORD_RE.findall(text):
        for i in range(0, len(w), max_len):  # very long words are cut into pieces
            out.append(w[i:i + max_len])
    assert "".join(out) == text
    return out


def encode_words(words, stoi, max_len):
    t = torch.full((len(words), max_len), PAD, dtype=torch.long)
    for i, w in enumerate(words):
        t[i, :len(w)] = torch.tensor([stoi.get(c, UNK) for c in w])
    return t


# ---------------------------------------------------------------- building blocks
class Block(nn.Module):
    def __init__(self, d, h, mlp=4, drop=0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, dropout=drop, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d), nn.Dropout(drop))

    def forward(self, x, causal=False, pad_mask=None):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1) if causal else None
        y = self.ln1(x)
        x = x + self.attn(y, y, y, attn_mask=mask, key_padding_mask=pad_mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class Stack(nn.Module):
    def __init__(self, d, h, n, ctx, drop=0.1):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, ctx, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(Block(d, h, drop=drop) for _ in range(n))
        self.ln = nn.LayerNorm(d)

    def forward(self, x, causal, pad_mask=None):
        x = x + self.pos[:, :x.size(1)]
        for b in self.blocks:
            x = b(x, causal, pad_mask)
        return self.ln(x)


# ---------------------------------------------------------------- BED-LM
class BEDLM(nn.Module):
    def __init__(self, vocab, L, ctx, d_byte=128, d=256, h=4, n_enc=1, n_back=4, n_dec=2, drop=0.1):
        super().__init__()
        self.L, self.vocab = L, vocab
        self.byte_emb = nn.Embedding(vocab, d_byte)            # tiny input table (~70 symbols)
        self.encoder = Stack(d_byte, h, n_enc, L + 1, drop)     # bidirectional, inside one word
        self.to_word = nn.Linear(d_byte, d)                     # word vector for the backbone
        self.backbone = Stack(d, h, n_back, ctx, drop)          # causal over words
        self.from_word = nn.Linear(d, d_byte)
        self.decoder = Stack(d_byte, h, n_dec, L + 1, drop)     # causal, spells next word
        self.head = nn.Linear(d_byte, vocab)                    # tiny output table

    def encode(self, words):                                    # words: [N, L] -> [N, d]
        N = words.size(0)
        x = torch.cat([torch.full((N, 1), BOW, device=words.device), words], 1)
        pad = x == PAD
        z = self.encoder(self.byte_emb(x), causal=False, pad_mask=pad)
        return self.to_word(z[:, 0])                            # CLS-style pooling at BOW slot

    def decode_logits(self, cond, words_in):                   # cond [N,d], words_in [N,k] -> [N,k+1,V]
        x = torch.cat([self.from_word(cond)[:, None], self.byte_emb(words_in)], 1)
        return self.head(self.decoder(x, causal=True))

    def forward(self, w):                                       # w: [B, T, L] packed words
        B, T, L = w.shape
        ctx = w[:, :-1]                                         # words 0..T-2 condition words 1..T-1
        h = self.backbone(self.encode(ctx.reshape(-1, L)).view(B, T - 1, -1), causal=True)
        tgt = w[:, 1:].reshape(-1, L)                           # word t+1 predicted from state t
        logits = self.decode_logits(h.reshape(-1, h.size(-1)), tgt)   # [N, L+1, V]
        # decoder input is [cond, b1..bL]; position i predicts b_{i+1}, and the slot after the
        # last byte predicts EOW. Padding after that is ignored.
        lens = (tgt != PAD).sum(1)
        y = torch.cat([tgt, torch.full_like(tgt[:, :1], PAD)], 1)
        y[torch.arange(len(y)), lens] = EOW
        return logits, y

    def loss(self, w):
        logits, y = self.forward(w)
        nll = F.cross_entropy(logits.reshape(-1, self.vocab), y.reshape(-1), ignore_index=PAD, reduction="sum")
        chars = (w[:, 1:] != PAD).sum()                         # characters actually predicted
        return nll, chars

    @torch.no_grad()
    def generate(self, prompt_words, n_words, itos, temp=0.8):
        w = prompt_words[None].clone()
        out = []
        for _ in range(n_words):
            ctx = w[:, -self.backbone.pos.size(1):]
            h = self.backbone(self.encode(ctx[0]).unsqueeze(0), causal=True)[:, -1]
            seq = torch.zeros((1, 0), dtype=torch.long)
            for _ in range(self.L):
                lg = self.decode_logits(h, seq)[:, -1, :] / temp
                lg[:, [PAD, BOW, UNK]] = -1e9
                nxt = torch.multinomial(F.softmax(lg, -1), 1)
                if nxt.item() == EOW:
                    break
                seq = torch.cat([seq, nxt], 1)
            bytes_ = seq[0]
            if len(bytes_) == 0:
                break
            word = torch.full((self.L,), PAD, dtype=torch.long)
            word[:len(bytes_)] = bytes_
            w = torch.cat([w, word[None, None]], 1)
            out.append("".join(itos.get(int(i), "?") for i in bytes_))
        return "".join(out)


# ---------------------------------------------------------------- char baseline
class CharLM(nn.Module):
    def __init__(self, vocab, ctx, d=256, h=4, n=4, drop=0.1):
        super().__init__()
        self.vocab = vocab
        self.emb = nn.Embedding(vocab, d)
        self.backbone = Stack(d, h, n, ctx, drop)
        self.head = nn.Linear(d, vocab)

    def loss(self, x):
        logits = self.head(self.backbone(self.emb(x[:, :-1]), causal=True))
        y = x[:, 1:]
        # denominator is characters, so bits-per-char is comparable across tokenizations
        chars = self.tok_chars[y].sum() if hasattr(self, "tok_chars") else torch.tensor(y.numel())
        return F.cross_entropy(logits.reshape(-1, self.vocab), y.reshape(-1), reduction="sum"), chars

    @torch.no_grad()
    def generate(self, prompt, n, itos, temp=0.8, mask_specials=True):
        x = prompt[None].clone()
        for _ in range(n):
            lg = self.head(self.backbone(self.emb(x[:, -self.backbone.pos.size(1):]), causal=True))[:, -1] / temp
            if mask_specials:
                lg[:, :SPECIALS] = -1e9
            x = torch.cat([x, torch.multinomial(F.softmax(lg, -1), 1)], 1)
        ids = x[0, len(prompt):]
        return itos(ids.tolist()) if callable(itos) else "".join(itos.get(int(i), "?") for i in ids)
