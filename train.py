import argparse, json, math, os, time, urllib.request
import torch
from bedlm import BEDLM, CharLM, build_vocab, split_words, encode_words, SPECIALS

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["bed", "bedp", "char", "bpe"], required=True)
p.add_argument("--data", default="data/shakespeare.txt")
p.add_argument("--minutes", type=float, default=12)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--ctx_words", type=int, default=64)
p.add_argument("--ctx_chars", type=int, default=256)
p.add_argument("--L", type=int, default=12)
p.add_argument("--bpe_vocab", type=int, default=1024)
p.add_argument("--ctx_tokens", type=int, default=0, help="0 = match ~ctx_chars of text")
p.add_argument("--d", type=int, default=256)
p.add_argument("--n_back", type=int, default=4)
p.add_argument("--n_enc", type=int, default=1)
p.add_argument("--n_dec", type=int, default=2)
p.add_argument("--d_byte", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--eval_every", type=int, default=200)
p.add_argument("--tag", default="")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
os.makedirs("results", exist_ok=True)
torch.manual_seed(a.seed)
torch.set_num_threads(4)

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
if not os.path.exists(a.data):
    os.makedirs(os.path.dirname(a.data) or ".", exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, a.data)
text = open(a.data).read()
stoi, itos = build_vocab(text)
V = len(stoi) + SPECIALS
cut = int(0.9 * len(text))
cut = text.rfind("\n\n", 0, cut) + 2          # split at a paragraph boundary
train_txt, val_txt = text[:cut], text[cut:]

if a.model == "bed":
    tr = encode_words(split_words(train_txt, a.L), stoi, a.L)
    va = encode_words(split_words(val_txt, a.L), stoi, a.L)
    span = a.ctx_words + 1
    model = BEDLM(V, a.L, a.ctx_words, a.d_byte, a.d, 4, a.n_enc, a.n_back, a.n_dec)
elif a.model == "bedp":
    # padding-free BED-LM: flat char stream + word start offsets; a sample is T+1 word indices
    from packed import PackedBEDLM
    def flat(txt):
        ws = split_words(txt, a.L)
        lens = torch.tensor([len(w) for w in ws])
        return torch.tensor([stoi[c] for c in txt]), torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lens, 0)])
    tr, va = flat(train_txt), flat(val_txt)
    span = a.ctx_words + 1
    model = PackedBEDLM(V, a.L, a.ctx_words, a.d_byte, a.d, 4, a.n_enc, a.n_back, a.n_dec)
elif a.model == "bpe":
    # GPT-2 style byte-level BPE, trained on the training split only
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator([train_txt], trainers.BpeTrainer(
        vocab_size=a.bpe_vocab, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    V = tok.get_vocab_size()
    tr = torch.tensor(tok.encode(train_txt).ids)
    va = torch.tensor(tok.encode(val_txt).ids)
    # characters covered by each token (text is ASCII, so 1 byte-level symbol = 1 char)
    tok_chars = torch.tensor([len(tok.id_to_token(i)) for i in range(V)])
    cpt = len(val_txt) / len(va)
    ctx = a.ctx_tokens or round(a.ctx_chars / cpt)
    print(f"bpe: vocab {V}, {cpt:.2f} chars/token, context {ctx} tokens", flush=True)
    span = ctx + 1
    model = CharLM(V, ctx, a.d, 4, a.n_back)
    model.tok_chars = tok_chars
else:
    tr = torch.tensor([stoi[c] for c in train_txt])
    va = torch.tensor([stoi[c] for c in val_txt])
    span = a.ctx_chars + 1
    model = CharLM(V, a.ctx_chars, a.d, 4, a.n_back)

n_params = sum(p.numel() for p in model.parameters())
print(f"{a.model}: {n_params/1e6:.2f}M params, vocab {V}", flush=True)


def batch(data, bs, gen=None):
    if a.model == "bedp":
        ids, starts = data
        ix = torch.randint(0, len(starts) - 1 - span, (bs,), generator=gen)
        return ids, starts, ix[:, None] + torch.arange(span)
    ix = torch.randint(0, len(data) - span, (bs,), generator=gen)
    return torch.stack([data[i:i + span] for i in ix])


@torch.no_grad()
def evaluate(n_batches=40):
    model.eval()
    g = torch.Generator().manual_seed(1234)         # same val windows every time
    nll = chars = 0.0
    for _ in range(n_batches):
        l, c = model.loss(batch(va, 32, g))
        nll += l.item(); chars += c.item()
    model.train()
    return nll / chars / math.log(2)                 # bits per character


opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.95))
budget = a.minutes * 60
t0 = time.time(); step = 0; chars_seen = 0; log = []
while True:
    el = time.time() - t0
    frac = min(el / budget, 1.0)
    lr = a.lr * min(1.0, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
    for g in opt.param_groups:
        g["lr"] = lr
    nll, c = model.loss(batch(tr, a.batch))
    loss = nll / c
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    step += 1; chars_seen += int(c)
    done = el >= budget
    if step % a.eval_every == 0 or done:
        bpc = evaluate()
        rec = dict(step=step, minutes=round(el / 60, 2), train_bpc=round(loss.item() / math.log(2), 4),
                   val_bpc=round(bpc, 4), chars_seen=chars_seen, chars_per_sec=int(chars_seen / max(el, 1e-9)))
        log.append(rec); print(json.dumps(rec), flush=True)
    if done:
        break

model.eval()
torch.manual_seed(7)
prompt_txt = "ROMEO:\nWhat light through yonder window "
if a.model == "bed":
    pw = encode_words(split_words(prompt_txt, a.L), stoi, a.L)
    sample = model.generate(pw, 80, itos)
elif a.model == "bedp":
    sample = model.generate([[stoi[c] for c in w] for w in split_words(prompt_txt, a.L)], 80, itos)
elif a.model == "bpe":
    sample = model.generate(torch.tensor(tok.encode(prompt_txt).ids), 100, tok.decode, mask_specials=False)
else:
    sample = model.generate(torch.tensor([stoi[c] for c in prompt_txt]), 320, itos)
print("SAMPLE:\n" + prompt_txt + sample)
json.dump(dict(args=vars(a), params=n_params, log=log, sample=prompt_txt + sample),
          open(os.path.join("results", f"results_{a.model}{a.tag}.json"), "w"), indent=1)
