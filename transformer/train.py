# #!/usr/bin/env python3
# """
# Train a Transformer for translation with the recipe from "Attention Is All You Need".

# Paper "base" defaults (all overridable):
#   6+6 layers, d_model 512, 8 heads, d_ff 2048, dropout 0.1
#   Adam(beta1=0.9, beta2=0.98, eps=1e-9), Noam schedule with 4000 warmup steps
#   label smoothing 0.1, ~25k source + ~25k target tokens per batch, 100k steps
#   average of the last 5 checkpoints -> <out-dir>/averaged.pt

# ONE csv file holds all the data (header row, one sentence pair per row, e.g. columns en,de).
# This script splits it into train/valid/test, learns a shared BPE vocabulary on the training
# part, and caches everything in <out-dir>/data. If the CSV has a 'split' column with
# train/valid/test values, that is used instead of a random split.

# Paper-scale run (needs a GPU; see download_wmt14.py):
#   python train.py --data wmt14.csv --out-dir ckpt_wmt14 --vocab-size 37000 --amp

# Small sample run (CPU/GPU friendly, Multi30k):
#   python train.py --data data.csv --out-dir ckpt_sample --vocab-size 8000 --layers 3 --d-model 256 --heads 4 --d-ff 1024 --warmup 1000 --batch-tokens 6000 --micro-tokens 6000 --max-steps 6000 --save-every 500

import argparse
import os
import random
# import time

import torch
# import torch.nn.functional as F

from common import build_data, get_device, Transformer, load_split, collate
# from common import (PAD, Transformer, average_checkpoints, build_data, collate, get_device,
                    # list_step_ckpts, load_split, make_batches, noam_factor, save_ckpt)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="ONE csv file with all sentence pairs")
    p.add_argument("--src-col", default="en", help="source-language column name")
    p.add_argument("--tgt-col", default="de", help="target-language column name")
    p.add_argument("--out-dir", default="checkpoints")
    # data split + vocabulary
    p.add_argument("--valid-size", type=int, default=1000, help="rows held out for validation")
    p.add_argument("--test-size", type=int, default=1000, help="rows held out for testing")
    p.add_argument("--vocab-size", type=int, default=37000, help="shared BPE vocabulary (paper: ~37k)")
    p.add_argument("--bpe-sample", type=int, default=4_000_000, help="max sentences used to learn BPE")
    p.add_argument("--rebuild-data", action="store_true", help="redo split/BPE even if cached")
    # model (paper base)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=2048)
    p.add_argument("--dropout", type=float, default=0.1)
    # optimisation (paper)
    p.add_argument("--warmup", type=int, default=4000)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--max-steps", type=int, default=100_000)
    p.add_argument("--batch-tokens", type=int, default=25_000,
                   help="source tokens (and ~target tokens) per optimiser step")
    p.add_argument("--micro-tokens", type=int, default=6_250,
                   help="tokens per forward/backward pass; gradients are accumulated until "
                        "--batch-tokens is reached (lower this if you run out of memory)")
    p.add_argument("--max-len", type=int, default=256, help="drop training pairs longer than this")
    p.add_argument("--clip", type=float, default=0.0, help="grad-norm clipping (paper: none)")
    p.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA")
    # bookkeeping
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--keep", type=int, default=5, help="checkpoints kept and averaged at the end")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


# @torch.no_grad()
# def validate(model, src, tgt, args, device):
#     model.eval()
#     total, ntok = 0.0, 0
#     for b in make_batches(src, tgt, args.micro_tokens, 10_000, shuffle=False):
#         s, ti, to = collate(b, src, tgt, device)
#         logits = model(s, ti)
#         total += F.cross_entropy(logits.float().view(-1, logits.size(-1)), to.view(-1),
#                                  ignore_index=PAD, reduction="sum").item()
#         ntok += (to != PAD).sum().item()
#     model.train()
#     return total / ntok


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    os.makedirs(args.out_dir, exist_ok=True)

    data_dir = os.path.join(args.out_dir, "data")
    tok = build_data(args.data, data_dir, args.src_col, args.tgt_col, args.vocab_size,
                     args.valid_size, args.test_size, args.seed, args.bpe_sample, args.rebuild_data)
    tr_src, tr_tgt = load_split(os.path.join(data_dir, "train.npz"))
    va_src, va_tgt = load_split(os.path.join(data_dir, "valid.npz"))

    cfg = dict(vocab=len(tok), d_model=args.d_model, n_heads=args.heads,
               n_layers=args.layers, d_ff=args.d_ff, dropout=args.dropout)
    model = Transformer(**cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    print(f"device={device}  vocab={len(tok)}  params={sum(p.numel() for p in model.parameters()):,}  "
          f"train pairs={len(tr_src):,}")

    src, tgt_in, tgt_out = collate([0], tr_src, tr_tgt, device)   # tr_src / tr_tgt go IN
    model.eval()
    with torch.no_grad():
        logits = model(src, tgt_in)
    print(logits)
    model.train()
#     step = 0
#     last_path = os.path.join(args.out_dir, "last.pt")
#     if args.resume and os.path.exists(last_path):
#         ck = torch.load(last_path, map_location=device, weights_only=False)
#         model.load_state_dict(ck["state"])
#         opt.load_state_dict(ck["opt"])
#         step = ck["step"]
#         print(f"resumed from step {step}")

#     accum = max(1, round(args.batch_tokens / args.micro_tokens))
#     print(f"~{accum * args.micro_tokens:,} tokens per step ({accum} x {args.micro_tokens}), "
#           f"{args.max_steps:,} steps, warmup {args.warmup}")
#     use_amp = args.amp and device == "cuda"
#     model.train()

#     def checkpoint():
#         vl = validate(model, va_src, va_tgt, args, device)
#         print(f"  [valid] step {step}: loss/token={vl:.4f}  ppl={2.718281828 ** vl:.2f}")
#         save_ckpt(os.path.join(args.out_dir, f"ckpt-{step}.pt"), model, cfg, tok, step)
#         for old in list_step_ckpts(args.out_dir)[:-args.keep]:
#             os.remove(old)
#         save_ckpt(last_path, model, cfg, tok, step, extra={"opt": opt.state_dict()})

#     run_loss, run_tok, t0 = 0.0, 0, time.time()
#     epoch = 0
#     while step < args.max_steps:
#         epoch += 1
#         micro = make_batches(tr_src, tr_tgt, args.micro_tokens, args.max_len, shuffle=True)
#         for g in range(0, len(micro) - accum + 1, accum):
#             group = micro[g:g + accum]
#             ntok = sum(len(tr_tgt[i]) + 1 for b in group for i in b)
#             step += 1
#             lr = noam_factor(step, args.d_model, args.warmup)
#             for pg in opt.param_groups:
#                 pg["lr"] = lr
#             for b in group:
#                 s, ti, to = collate(b, tr_src, tr_tgt, device)
#                 with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
#                     logits = model(s, ti)
#                 loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), to.view(-1),
#                                        ignore_index=PAD, label_smoothing=args.label_smoothing,
#                                        reduction="sum") / ntok
#                 loss.backward()
#                 run_loss += loss.item() * ntok
#             run_tok += ntok
#             if args.clip > 0:
#                 torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
#             opt.step()
#             opt.zero_grad(set_to_none=True)

#             if step % args.log_every == 0:
#                 print(f"step {step:6d} | epoch {epoch} | loss {run_loss / run_tok:.4f} | lr {lr:.2e} | "
#                       f"{run_tok / (time.time() - t0):,.0f} tgt tok/s")
#                 run_loss, run_tok, t0 = 0.0, 0, time.time()
#             if step % args.save_every == 0 or step >= args.max_steps:
#                 checkpoint()
#             if step >= args.max_steps:
#                 break

#     ckpts = list_step_ckpts(args.out_dir)[-args.keep:]
#     out = average_checkpoints(ckpts, os.path.join(args.out_dir, "averaged.pt"))
#     print(f"averaged {len(ckpts)} checkpoints -> {out}")


if __name__ == "__main__":
    main()