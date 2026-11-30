# """
# Shared code for the "Attention Is All You Need" (Vaswani et al., 2017) translation setup.

# Faithful to the paper:
#   * encoder-decoder Transformer, post-LayerNorm, sinusoidal positions
#   * base config: 6 layers, d_model=512, 8 heads, d_ff=2048, dropout=0.1
#   * one shared BPE vocabulary; the source embedding, target embedding and the
#     pre-softmax linear layer share ONE weight matrix; embeddings scaled by sqrt(d_model)
#   * residual dropout only (on sub-layer outputs and on embedding+position sums)
#   * Noam learning-rate schedule, label smoothing, token-count based batching
#   * beam search (beam 4, length penalty alpha 0.6, max length = input + 50)
#   * averaging of the last N checkpoints
# """
import csv
# import glob
import math
import os
import random
# import sys

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
# import torch.nn.functional as F

PAD, BOS, EOS, UNK = 0, 1, 2, 3  # must match the ids used when training SentencePiece


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

class SinusoidalPositionalEmbedding(nn.Module):

    def __init__(self, d_model, max_len):
        super().__init__()

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(
            max_len,
            dtype=torch.float
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)

        pe[:, 1::2] = torch.cos(
            position * div_term[:pe[:, 1::2].shape[1]]
        )

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):

        seq_len = x.size(1)

        return x + self.pe[:, :seq_len, :]


class MultiHeadSelfAttention(nn.Module):

    def __init__(self, d_model=512, num_heads=8):
        super().__init__()

        assert d_model % num_heads == 0 # ensures that the embedding dimension can be divided equally among all attention heads.

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Learnable projection matrices
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)

        # Final output projection
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, X, padding_mask=None): # An optional mask that identifies which tokens are actual tokens and which are padding tokens.

        batch_size, seq_len, d_model = X.shape

        # Step 1: Generate Query, Key, Value
        Q = self.W_Q(X)
        K = self.W_K(X)
        V = self.W_V(X)

        # Step 2: Split into multiple heads
        # It simply changes the way the tensor is organized.
        # Move the number of heads to before the sequence length
        Q = Q.view(
            batch_size, seq_len,
            self.num_heads, self.d_k
        ).transpose(1, 2)

        K = K.view(
            batch_size, seq_len,
            self.num_heads, self.d_k
        ).transpose(1, 2)

        V = V.view(
            batch_size, seq_len,
            self.num_heads, self.d_k
        ).transpose(1, 2)

        # Shapes: (batch, heads, seq_len, d_k)

        # Step 3: Calculate attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1))

        # Step 4: Scale scores
        scores = scores / math.sqrt(self.d_k)

        # Step 5: Mask padding tokens if present
        if padding_mask is not None:
            # padding_mask shape: (batch, seq_len)
            mask = padding_mask[:, None, None, :]
            scores = scores.masked_fill(
                ~mask, float("-inf")
            )

        # Step 6: Softmax
        attention_weights = torch.softmax(
            scores, 
            dim=-1
        )

        # Step 7: Multiply by Value vectors
        context = torch.matmul(
            attention_weights, V
        )

        # Step 8: Concatenate heads
        context = context.transpose(1, 2).contiguous()

        context = context.view(
            batch_size, seq_len, d_model
        )

        # Step 9: Final linear projection
        output = self.W_O(context)

        return output, attention_weights

class FeedForward(nn.Module):

    def __init__(
        self,
        d_model,
        hidden_dim,
        dropout=0.1
    ):
        super().__init__()

        self.network = nn.Sequential(

            # First linear layer
            nn.Linear(d_model, hidden_dim),

            # Activation
            nn.GELU(),

            # Second linear layer
            nn.Linear(hidden_dim, d_model),

            # Dropout
            nn.Dropout(dropout)
        )

    def forward(self, x):

        return self.network(x)


# class EncoderLayer(nn.Module):
#     def __init__(self, d, h, ff, p):
#         super().__init__()
#         self.attn, self.ff = MultiHeadAttention(d, h), FeedForward(d, ff)
#         self.n1, self.n2, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(p)

#     def forward(self, x, mask):
#         x = self.n1(x + self.drop(self.attn(x, x, x, mask)))   # LayerNorm(x + Sublayer(x))
#         return self.n2(x + self.drop(self.ff(x)))


# class DecoderLayer(nn.Module):
#     def __init__(self, d, h, ff, p):
#         super().__init__()
#         self.self_attn, self.cross_attn = MultiHeadAttention(d, h), MultiHeadAttention(d, h)
#         self.ff = FeedForward(d, ff)
#         self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
#         self.drop = nn.Dropout(p)

#     def forward(self, x, enc, src_mask, tgt_mask):
#         x = self.n1(x + self.drop(self.self_attn(x, x, x, tgt_mask)))
#         x = self.n2(x + self.drop(self.cross_attn(x, enc, enc, src_mask)))
#         return self.n3(x + self.drop(self.ff(x)))


class Transformer(nn.Module):
    def __init__(self, vocab, d_model=512, n_heads=8, n_layers=6, d_ff=2048,
                 dropout=0.1, max_len=1024):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab, d_model, padding_idx=PAD)  # shared: src, tgt, softmax
        self.drop = nn.Dropout(dropout)
#         self.enc = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
#         self.dec = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])

        self.pos = SinusoidalPositionalEmbedding(d_model, max_len)

#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nn.init.xavier_uniform_(m.weight)
#                 nn.init.zeros_(m.bias)
#         nn.init.normal_(self.emb.weight, mean=0.0, std=d_model ** -0.5)
#         with torch.no_grad():
#             self.emb.weight[PAD].zero_()

    def embed(self, x):
        token_embedding = self.emb(x) 
        print("================================")
        print(f"Token IDs for first sample: {x}\n")
        print(f"Token embedding:")
        print(token_embedding)

        x = self.pos(token_embedding)
        # x = self.pos(self.emb(x) * math.sqrt(self.d_model))

        print(f"\nPositional embedding:")
        print(x)
        print("================================")

        return self.drop(x)

    def encode(self, src):
        src_mask = (src != PAD)[:, None, None, :]
        x = self.embed(src)
#         for layer in self.enc:
#             x = layer(x, src_mask)
        return x, src_mask

#     def decode(self, tgt_in, enc, src_mask):
#         T = tgt_in.size(1)
#         causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device))
#         tgt_mask = causal[None, None] & (tgt_in != PAD)[:, None, None, :]
#         x = self.embed(tgt_in)
#         for layer in self.dec:
#             x = layer(x, enc, src_mask, tgt_mask)
#         return F.linear(x, self.emb.weight)  # pre-softmax linear shares the embedding matrix

    def forward(self, src, tgt_in):
        enc, src_mask = self.encode(src)
#         return self.decode(tgt_in, enc, src_mask)


# # ================================================================= beam search
# @torch.no_grad()
# def beam_search(model, src_ids, device, beam=4, alpha=0.6, max_extra=50):
#     """Beam search with GNMT length penalty lp(n) = ((5+n)/6)^alpha.
#     Max output length = input length + max_extra (paper: +50). Returns list of token ids."""
#     model.eval()
#     src = torch.tensor([list(src_ids) + [EOS]], device=device)
#     enc, src_mask = model.encode(src)
#     enc, src_mask = enc.expand(beam, -1, -1), src_mask.expand(beam, -1, -1, -1)
#     max_len = src.size(1) + max_extra
#     lp = lambda n: ((5.0 + n) / 6.0) ** alpha

#     seqs = torch.full((beam, 1), BOS, dtype=torch.long, device=device)
#     scores = torch.full((beam,), float("-inf"), device=device)
#     scores[0] = 0.0
#     finished = []  # (normalised score, tokens)

#     for t in range(max_len):
#         logp = F.log_softmax(model.decode(seqs, enc, src_mask)[:, -1].float(), dim=-1)
#         V = logp.size(-1)
#         top_s, top_i = (scores[:, None] + logp).view(-1).topk(2 * beam)
#         keep_b, keep_tok, keep_s = [], [], []
#         for rank, (s, i) in enumerate(zip(top_s.tolist(), top_i.tolist())):
#             if s == float("-inf"):
#                 continue
#             b, tok = divmod(i, V)
#             if tok == EOS:
#                 if rank < beam:
#                     finished.append((s / lp(t + 1), seqs[b, 1:].tolist()))
#             elif len(keep_b) < beam:
#                 keep_b.append(b), keep_tok.append(tok), keep_s.append(s)
#         if len(keep_b) < beam:  # cannot happen with a real vocabulary; safety net
#             break
#         seqs = torch.cat([seqs[keep_b], torch.tensor(keep_tok, device=device)[:, None]], dim=1)
#         scores = torch.tensor(keep_s, device=device)
#         # stop when no alive hypothesis can still beat the best finished one
#         if len(finished) >= beam and max(f[0] for f in finished) >= scores.max().item() / lp(max_len):
#             break

#     if not finished:
#         finished = [(scores[i].item() / lp(seqs.size(1) - 1), seqs[i, 1:].tolist()) for i in range(beam)]
#     return max(finished, key=lambda f: f[0])[1]


class Tokenizer:
    """Shared source/target BPE (SentencePiece). Self-contained: can be built from bytes."""

    def __init__(self, path=None, proto=None):
        self.proto = proto if proto is not None else open(path, "rb").read()
        self.sp = spm.SentencePieceProcessor(model_proto=self.proto)

    def __len__(self):
        return self.sp.get_piece_size()

    def encode(self, text):
        return self.sp.encode(text)

    def decode(self, ids):
        return self.sp.decode([i for i in ids if i > UNK])


def save_split(path, src_seqs, tgt_seqs):
    def flat(seqs):
        lens = np.array([len(s) for s in seqs], dtype=np.int64)
        off = np.concatenate([[0], np.cumsum(lens)])
        return np.fromiter((t for s in seqs for t in s), dtype=np.int32, count=int(off[-1])), off
    sf, so = flat(src_seqs)
    tf, to = flat(tgt_seqs)
    np.savez(path, src=sf, src_off=so, tgt=tf, tgt_off=to)


def load_split(path):
    d = np.load(path)
    s, so, t, to = d["src"], d["src_off"], d["tgt"], d["tgt_off"]
    n = len(so) - 1
    return [s[so[i]:so[i + 1]] for i in range(n)], [t[to[i]:to[i + 1]] for i in range(n)]

# def collate(indices, src, tgt, device):
#     """src = ids + <eos>;  decoder input = <bos> + ids;  decoder target = ids + <eos>."""
#     S = [list(src[i]) + [EOS] for i in indices]
#     Ti = [[BOS] + list(tgt[i]) for i in indices]
#     To = [list(tgt[i]) + [EOS] for i in indices]
#     pad = lambda seqs: torch.tensor([s + [PAD] * (max(map(len, seqs)) - len(s)) for s in seqs],
#                                     dtype=torch.long, device=device)
#     return pad(S), pad(Ti), pad(To)

# def make_batches(src, tgt, max_tokens, max_len, shuffle=True, rng=None):
#     """Batch sentence pairs of similar length so each batch has about max_tokens
#     (padded) source tokens and max_tokens target tokens."""
#     rng = rng or random
#     idx = [i for i in range(len(src)) if 0 < len(src[i]) < max_len and 0 < len(tgt[i]) < max_len]
#     if shuffle:
#         rng.shuffle(idx)
#     idx.sort(key=lambda i: max(len(src[i]) + 1, len(tgt[i]) + 1))
#     batches, cur, cur_max = [], [], 0
#     for i in idx:
#         m = max(cur_max, len(src[i]) + 1, len(tgt[i]) + 1)
#         if cur and m * (len(cur) + 1) > max_tokens:
#             batches.append(cur)
#             cur, m = [], max(len(src[i]) + 1, len(tgt[i]) + 1)
#         cur.append(i)
#         cur_max = m
#     if cur:
#         batches.append(cur)
#     if shuffle:
#         rng.shuffle(batches)
#     return batches


# def collate(indices, src, tgt, device):
#     """src = ids + <eos>;  decoder input = <bos> + ids;  decoder target = ids + <eos>."""
#     S = [list(src[i]) + [EOS] for i in indices]
#     Ti = [[BOS] + list(tgt[i]) for i in indices]
#     To = [list(tgt[i]) + [EOS] for i in indices]
#     pad = lambda seqs: torch.tensor([s + [PAD] * (max(map(len, seqs)) - len(s)) for s in seqs],
#                                     dtype=torch.long, device=device)
#     return pad(S), pad(Ti), pad(To)


# ============================================== one CSV  ->  split + BPE + cache
# csv.field_size_limit(sys.maxsize)


def read_csv(path, src_col, tgt_col):
    """Read ONE csv file (header row required). Returns a list of (src, tgt, split) where
    split is the value of an optional 'split' column (train/valid/test) or None."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for col in (src_col, tgt_col):
            if col not in (reader.fieldnames or []):
                raise SystemExit(f"{path}: column '{col}' not found; columns are {reader.fieldnames}")
        for r in reader:
            s, t = " ".join((r[src_col] or "").split()), " ".join((r[tgt_col] or "").split())
            if s and t:
                rows.append((s, t, (r.get("split") or "").strip().lower() or None))
    return rows


def split_rows(rows, valid_size, test_size, seed):
    """Use the CSV's 'split' column if every row has one, otherwise split randomly."""
    if all(r[2] in ("train", "valid", "test") for r in rows):
        return {sp: [r[:2] for r in rows if r[2] == sp] for sp in ("train", "valid", "test")}
    rows = [r[:2] for r in rows]
    random.Random(seed).shuffle(rows)
    if valid_size + test_size >= len(rows):
        raise SystemExit(f"only {len(rows)} rows; need more than valid+test = {valid_size + test_size}")
    return {"valid": rows[:valid_size], "test": rows[valid_size:valid_size + test_size],
            "train": rows[valid_size + test_size:]}


def build_data(csv_path, out_dir, src_col, tgt_col, vocab_size, valid_size, test_size,
               seed, bpe_sample, rebuild=False):
    """One CSV -> train/valid/test split -> ONE shared BPE vocabulary (learned on the training
    part only) -> encoded .npz files cached in out_dir. Also writes out_dir/test.csv for infer.py."""
    prefix = os.path.join(out_dir, "spm")
    done = all(os.path.exists(os.path.join(out_dir, f)) for f in
               ["spm.model", "train.npz", "valid.npz", "test.npz"])
    if done and not rebuild:
        print(f"re-using prepared data in {out_dir} (use --rebuild-data to redo)")
        return Tokenizer(path=prefix + ".model")

    os.makedirs(out_dir, exist_ok=True)
    rows = read_csv(csv_path, src_col, tgt_col)

    print("================================")
    print(f"Total data loaded: {len(rows):,}")
    if rows:
        source, target, extra = rows[0]
        print(f"Source (English): {source}")
        print(f"Target (German): {target}")
        print(f"Extra column: {extra}")
        print("================================")

    sets = split_rows(rows, valid_size, test_size, seed)
    print(f"{len(rows):,} pairs -> train {len(sets['train']):,} / valid {len(sets['valid']):,} "
          f"/ test {len(sets['test']):,}")
    print("================================")

    tmp = os.path.join(out_dir, "bpe_train.txt")
    with open(tmp, "w", encoding="utf-8") as f:
        for s, t in sets["train"]:
            f.write(s + "\n" + t + "\n")
    spm.SentencePieceTrainer.train(
        input=tmp, model_prefix=prefix, vocab_size=vocab_size, model_type="bpe",
        character_coverage=1.0, input_sentence_size=bpe_sample, shuffle_input_sentence=True,
        hard_vocab_limit=False, pad_id=PAD, bos_id=BOS, eos_id=EOS, unk_id=UNK, minloglevel=2)
    print("================================")
    os.remove(tmp)
    tok = Tokenizer(path=prefix + ".model")
    print(f"BPE model: {prefix}")
    print(f"BPE vocabulary size: {len(tok)}")
    sample = 0
    print(f"BPE vocabulary sample:")
    for i in range(0,20):
        print(f"ID: {i:4d} | Token: {tok.sp.id_to_piece(i)}")
    print("================================")
    
    dataset_stats = {}
    # Process each dataset separately:
    # sp = dataset name ('train', 'valid', or 'test')
    # pairs = list of (source_sentence, target_sentence) pairs
    for sp, pairs in sets.items():
        src_ids, tgt_ids = [], []

        for i in range(0, len(pairs), 100_000):
        # Process the dataset in chunks of 100,000 sentence pairs.
        # Chunking helps manage memory when working with large datasets.
            chunk = pairs[i:i + 100_000]
            src_ids += tok.sp.encode([p[0] for p in chunk])     # "Hello world" -> [125, 456]
            tgt_ids += tok.sp.encode([p[1] for p in chunk])     # "Hallo Welt" -> [321, 654]
        save_path = os.path.join(out_dir, f"{sp}.npz")
        save_split(save_path, src_ids, tgt_ids)

        total_src_tokens = sum(len(s) for s in src_ids)
        total_tgt_tokens = sum(len(s) for s in tgt_ids)

        dataset_stats[sp] = {
            "pairs": len(pairs),
            "src_tokens": total_src_tokens,
            "tgt_tokens": total_tgt_tokens,
            "src_avg": total_src_tokens / max(len(src_ids), 1),
            "tgt_avg": total_tgt_tokens / max(len(tgt_ids), 1),
            "file": save_path
        }
        print(f"Sentence pairs       : {len(pairs):,}")
        print(f"Source tokens        : {total_src_tokens:,}")
        print(f"Target tokens        : {total_tgt_tokens:,}")
        print(f"Avg source length    : {dataset_stats[sp]['src_avg']:.2f}")
        print(f"Avg target length    : {dataset_stats[sp]['tgt_avg']:.2f}")
        print(f"Saved file           : {save_path}")
        print("--------------------------------")

    # Create a separate test.csv file containing the original source and target sentences.
    test_data_path = os.path.join(out_dir, "test.csv")
    with open(test_data_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([src_col, tgt_col])
        w.writerows(sets["test"])
    print(f"Test data exported at: {test_data_path}")
    print("================================")
    return tok


# # ============================================================== checkpoints
# def noam_factor(step, d_model, warmup):
#     """lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)"""
#     step = max(step, 1)
#     return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


# def save_ckpt(path, model, cfg, tok, step, extra=None):
#     obj = {"cfg": cfg, "state": model.state_dict(), "spm": tok.proto, "step": step}
#     if extra:
#         obj.update(extra)
#     torch.save(obj, path)


# def load_model(path, device):
#     ck = torch.load(path, map_location=device, weights_only=False)
#     model = Transformer(**ck["cfg"]).to(device)
#     model.load_state_dict(ck["state"])
#     model.eval()
#     return model, Tokenizer(proto=ck["spm"])


# def average_checkpoints(paths, out_path):
#     """Average the weights of several checkpoints (paper: last 5 for base models)."""
#     avg, ck = None, None
#     for p in paths:
#         ck = torch.load(p, map_location="cpu", weights_only=False)
#         if avg is None:
#             avg = {k: v.clone().double() if v.is_floating_point() else v.clone() for k, v in ck["state"].items()}
#         else:
#             for k, v in ck["state"].items():
#                 if v.is_floating_point():
#                     avg[k] += v.double()
#     for k, v in avg.items():
#         if v.is_floating_point():
#             avg[k] = (v / len(paths)).to(ck["state"][k].dtype)
#     ck["state"] = avg
#     torch.save(ck, out_path)
#     return out_path


# def list_step_ckpts(out_dir):
#     files = glob.glob(os.path.join(out_dir, "ckpt-*.pt"))
#     return sorted(files, key=lambda f: int(os.path.basename(f)[5:-3]))