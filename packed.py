"""Padding-free BED-LM.

The byte encoder and byte decoder run on one flat stream holding every byte of every word in the
batch, back to back. Attention is computed only between bytes of the same word, as a sparse list
of (query, key) pairs, so no PAD symbols exist anywhere and no compute is spent on them.
Cost per word is O(n) for the linear/MLP layers and O(n^2) for attention, with n the word's
real length.

On a GPU the same thing is usually done with FlashAttention's variable-length kernel
(cu_seqlens) or FlexAttention with a document mask; this pure-PyTorch version runs anywhere.

Parameter names match bedlm.BEDLM, so a padded model's weights load into this one unchanged.
"""
import math, warnings
warnings.filterwarnings("ignore", message="index_reduce")
import torch, torch.nn as nn, torch.nn.functional as F
from bedlm import Stack, BOW, EOW, PAD, UNK


# ---------------------------------------------------------------- segment (per-word) attention
def segment_pairs(seg_len, causal):
    """seg_len: [S] lengths of segments laid out back to back in a flat stream of N=sum positions.
    Returns (qi, ki): every query position paired with each key it may attend to, plus pos-in-segment."""
    dev = seg_len.device
    N = int(seg_len.sum())
    seg = torch.repeat_interleave(torch.arange(len(seg_len), device=dev), seg_len)
    start = torch.cumsum(seg_len, 0) - seg_len                   # first position of each segment
    pos = torch.arange(N, device=dev) - start[seg]               # position inside the segment
    n_keys = pos + 1 if causal else seg_len[seg]                 # how many keys each query sees
    qi = torch.repeat_interleave(torch.arange(N, device=dev), n_keys)
    first = torch.cumsum(n_keys, 0) - n_keys
    ki = start[seg][qi] + (torch.arange(len(qi), device=dev) - first[qi])
    return qi, ki, pos


class SegmentAttention(nn.Module):
    """Multi-head attention restricted to (qi, ki) pairs. Same parameter layout as nn.MultiheadAttention."""

    def __init__(self, d, h, drop=0.1):
        super().__init__()
        self.h, self.dk = h, d // h
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d, d))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * d))
        self.out_proj = nn.Linear(d, d)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)
        self.drop = drop

    def forward(self, x, qi, ki):                                # x: [N, d] flat stream
        N = x.size(0)
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).view(N, 3, self.h, self.dk).unbind(1)
        s = (q[qi] * k[ki]).sum(-1) / math.sqrt(self.dk)        # [P, h] one score per allowed pair
        m = torch.full((N, self.h), -1e30, device=x.device).index_reduce(0, qi, s.detach(), "amax")
        e = torch.exp(s - m[qi])                                 # softmax over each query's keys
        z = torch.zeros(N, self.h, device=x.device).index_add(0, qi, e)
        p = F.dropout(e / z[qi], self.drop, self.training)
        out = torch.zeros(N, self.h, self.dk, device=x.device).index_add(0, qi, p[..., None] * v[ki])
        return self.out_proj(out.reshape(N, -1))


class SegBlock(nn.Module):
    def __init__(self, d, h, mlp=4, drop=0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = SegmentAttention(d, h, drop)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d), nn.Dropout(drop))

    def forward(self, x, qi, ki):
        x = x + self.attn(self.ln1(x), qi, ki)
        return x + self.mlp(self.ln2(x))


class SegStack(nn.Module):
    def __init__(self, d, h, n, max_len, drop=0.1):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))      # position inside the word
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(SegBlock(d, h, drop=drop) for _ in range(n))
        self.ln = nn.LayerNorm(d)

    def forward(self, x, seg_len, causal):                       # x: [N, d], seg_len: [S]
        qi, ki, pos = segment_pairs(seg_len, causal)
        x = x + self.pos[0, pos]
        for b in self.blocks:
            x = b(x, qi, ki)
        return self.ln(x)


# ---------------------------------------------------------------- model
class PackedBEDLM(nn.Module):
    """Data is the flat char-id stream `ids` plus `starts`, where word j is ids[starts[j]:starts[j+1]].
    A batch is `wid` [B, T]: global indices of T consecutive words per sample."""

    def __init__(self, vocab, L, ctx, d_byte=128, d=256, h=4, n_enc=1, n_back=4, n_dec=2, drop=0.1):
        super().__init__()
        self.L, self.vocab = L, vocab
        self.byte_emb = nn.Embedding(vocab, d_byte)
        self.encoder = SegStack(d_byte, h, n_enc, L + 1, drop)
        self.to_word = nn.Linear(d_byte, d)
        self.backbone = Stack(d, h, n_back, ctx, drop)           # dense causal over words: nothing to pad
        self.from_word = nn.Linear(d, d_byte)
        self.decoder = SegStack(d_byte, h, n_dec, L + 1, drop)
        self.head = nn.Linear(d_byte, vocab)

    @staticmethod
    def gather_bytes(ids, starts, words):
        """Flat bytes of `words` (1-D global word indices), back to back, and each word's length."""
        lens = starts[words + 1] - starts[words]
        seg = torch.repeat_interleave(torch.arange(len(words)), lens)
        off = torch.arange(int(lens.sum())) - (torch.cumsum(lens, 0) - lens)[seg]
        return ids[starts[words][seg] + off], lens

    def encode(self, flat, lens):
        """flat: bytes of W words back to back, lens: [W]. Each word gets a BOW slot in front;
        that slot's output is the word vector. Returns [W, d]."""
        seg_len = lens + 1
        bow_at = torch.cumsum(seg_len, 0) - seg_len              # where each word's BOW goes
        x = torch.empty(int(seg_len.sum()), dtype=torch.long)
        mask = torch.ones(len(x), dtype=torch.bool); mask[bow_at] = False
        x[bow_at] = BOW; x[mask] = flat
        z = self.encoder(self.byte_emb(x), seg_len, causal=False)
        return self.to_word(z[bow_at])

    def decode_logits(self, cond, flat, lens):
        """cond: [W, d] backbone state for each word to spell; flat/lens: the bytes fed so far.
        Each segment is [cond, b1..bn]; output position i predicts byte i+1 (or EOW). [sum(n+1), V]"""
        seg_len = lens + 1
        c_at = torch.cumsum(seg_len, 0) - seg_len
        x = torch.empty(int(seg_len.sum()), self.byte_emb.embedding_dim)
        mask = torch.ones(len(x), dtype=torch.bool); mask[c_at] = False
        x[c_at] = self.from_word(cond)
        x[mask] = self.byte_emb(flat)
        return self.head(self.decoder(x, seg_len, causal=True)), c_at

    def loss(self, batch):
        ids, starts, wid = batch                                  # wid: [B, T]
        B, T = wid.shape
        ctx_bytes, ctx_lens = self.gather_bytes(ids, starts, wid[:, :-1].reshape(-1))
        h = self.backbone(self.encode(ctx_bytes, ctx_lens).view(B, T - 1, -1), causal=True)
        tgt_bytes, tgt_lens = self.gather_bytes(ids, starts, wid[:, 1:].reshape(-1))
        logits, c_at = self.decode_logits(h.reshape(-1, h.size(-1)), tgt_bytes, tgt_lens)
        # targets: segment [cond, b1..bn] predicts [b1..bn, EOW]
        y = torch.empty(len(logits), dtype=torch.long)
        eow_at = c_at + tgt_lens
        mask = torch.ones(len(y), dtype=torch.bool); mask[eow_at] = False
        y[eow_at] = EOW; y[mask] = tgt_bytes
        nll = F.cross_entropy(logits, y, reduction="sum")
        return nll, tgt_lens.sum()

    @torch.no_grad()
    def generate(self, prompt_words, n_words, itos, temp=0.8):
        """prompt_words: list of lists of char ids."""
        words = [torch.tensor(w) for w in prompt_words]
        out = []
        for _ in range(n_words):
            ctx = words[-self.backbone.pos.size(1):]
            lens = torch.tensor([len(w) for w in ctx])
            h = self.backbone(self.encode(torch.cat(ctx), lens)[None], causal=True)[:, -1]
            seq = []
            for _ in range(self.L):
                flat = torch.tensor(seq, dtype=torch.long)
                lg = self.decode_logits(h, flat, torch.tensor([len(seq)]))[0][-1] / temp
                lg[[PAD, BOW, UNK]] = -1e9
                nxt = int(torch.multinomial(F.softmax(lg, -1), 1))
                if nxt == EOW:
                    break
                seq.append(nxt)
            if not seq:
                break
            words.append(torch.tensor(seq))
            out.append("".join(itos.get(i, "?") for i in seq))
        return "".join(out)
