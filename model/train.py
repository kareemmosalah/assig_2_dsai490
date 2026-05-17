"""
train.py  –  Train all four models for DSAI 490 Assignment 2.

Usage:
    python train.py                       # trains all 4 models
    python train.py --model mlp           # train one model only
    python train.py --epochs 20           # override epoch count

Outputs (saved in the same folder):
    mlp_weights.pt
    vae_weights.pt
    gan_G_weights.pt  /  gan_D_weights.pt
    transformer_weights.pt
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from dataset import DatesDataset
from models  import (MLPDateGen, ConditionalVAE,
                     ConditionalGAN_G, ConditionalGAN_D,
                     TransformerDateGen, NOISE_DIM)
from vocab   import (N_OUT, PAD_IDX, SOS_IDX, EOS_IDX,
                     DATE_LEN, COND_VOCAB, evaluate_predictions)

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_PATH  = Path(__file__).parent.parent / 'data' / 'data.txt'
BATCH_SIZE = 4096
VAL_FRAC   = 0.10


def build_loaders():
    full_ds = DatesDataset(DATA_PATH)
    n_val   = int(VAL_FRAC * len(full_ds))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f'Train: {n_train:,}  |  Val: {n_val:,}  |  Device: {DEVICE}')
    return train_loader, val_loader, val_ds


def batch_eval(model, val_ds, model_type='transformer') -> dict:
    """Quick batch evaluation on the full validation set."""
    preds = []; conds = []
    # Collect all validation conditions
    all_cv = torch.stack([val_ds[i][0] for i in range(len(val_ds))])
    all_ct = [[COND_VOCAB[j] for j in cv.tolist()] for cv in all_cv]

    model.eval()
    with torch.no_grad():
        if model_type == 'transformer':
            for start in range(0, len(all_cv), 512):
                batch = all_cv[start:start+512].to(DEVICE)
                preds.extend(model.generate_batch(batch))
        elif model_type in ('mlp', 'gan'):
            if model_type == 'gan':
                noise = torch.randn(len(all_cv), NOISE_DIM)
                logits = model(noise.to(DEVICE), all_cv.to(DEVICE))
            else:
                logits = model(all_cv.to(DEVICE))
            ids = logits.argmax(-1).cpu()
            from vocab import IDX2OUT
            for row in ids:
                preds.append(''.join(IDX2OUT.get(x.item(), '?') for x in row
                                     if IDX2OUT.get(x.item(), '') not in ('<PAD>', '<SOS>', '<EOS>')))
        else:  # vae
            for cv in all_cv:
                preds.append(model.generate(cv))

    return evaluate_predictions(preds, all_ct)


# ═══════════════════════════════════════════════════════════════════════════════
def train_mlp(epochs: int = 15):
    print('\n' + '='*60)
    print('MODEL 1 – MLP  (outside course)')
    print('='*60)
    train_loader, val_loader, val_ds = build_loaders()
    model = MLPDateGen().to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
    t0 = time.time()
    train_losses, val_losses = [], []

    for ep in range(epochs):
        model.train(); tl = 0
        for cond, seq in train_loader:
            cond, seq = cond.to(DEVICE), seq.to(DEVICE)
            tgt  = seq[:, 1:1+DATE_LEN]
            loss = F.cross_entropy(model(cond).reshape(-1, N_OUT),
                                   tgt.reshape(-1), ignore_index=PAD_IDX)
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item()
        model.eval(); vl = 0
        with torch.no_grad():
            for cond, seq in val_loader:
                cond, seq = cond.to(DEVICE), seq.to(DEVICE)
                tgt = seq[:, 1:1+DATE_LEN]
                vl += F.cross_entropy(model(cond).reshape(-1, N_OUT),
                                      tgt.reshape(-1), ignore_index=PAD_IDX).item()
        train_losses.append(tl / len(train_loader))
        val_losses.append(vl / len(val_loader))
        print(f'  Ep {ep+1:02d}/{epochs} | train={train_losses[-1]:.4f}  val={val_losses[-1]:.4f}  ({time.time()-t0:.0f}s)')

    torch.save(model.state_dict(), Path(__file__).parent / 'mlp_weights.pt')
    sc = batch_eval(model, val_ds, 'mlp')
    print(f'  MLP | ALL={sc["all"]:.1%} day={sc["day"]:.1%} month={sc["month"]:.1%} '
          f'leap={sc["leap"]:.1%} decade={sc["decade"]:.1%}')
    return train_losses, val_losses


# ═══════════════════════════════════════════════════════════════════════════════
def train_vae(epochs: int = 10, kl_weight: float = 0.001):
    print('\n' + '='*60)
    print('MODEL 2 – Conditional VAE  (from course)')
    print('='*60)
    train_loader, val_loader, val_ds = build_loaders()
    model = ConditionalVAE().to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=2e-3)
    t0 = time.time()
    train_losses = []

    for ep in range(epochs):
        model.train(); tl = 0
        for cond, seq in train_loader:
            cond, seq = cond.to(DEVICE), seq.to(DEVICE)
            logits, mu, lv = model(cond, seq)
            rec  = F.cross_entropy(logits.reshape(-1, N_OUT),
                                   seq[:, 1:].reshape(-1), ignore_index=PAD_IDX)
            kl   = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).mean()
            loss = rec + kl_weight * kl
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item()
        train_losses.append(tl / len(train_loader))
        print(f'  Ep {ep+1:02d}/{epochs} | loss={train_losses[-1]:.4f}  ({time.time()-t0:.0f}s)')

    torch.save(model.state_dict(), Path(__file__).parent / 'vae_weights.pt')
    sc = batch_eval(model, val_ds, 'vae')
    print(f'  VAE | ALL={sc["all"]:.1%} day={sc["day"]:.1%} month={sc["month"]:.1%} '
          f'leap={sc["leap"]:.1%} decade={sc["decade"]:.1%}')
    return train_losses


# ═══════════════════════════════════════════════════════════════════════════════
def train_gan(pretrain_epochs: int = 3, adv_epochs: int = 2):
    print('\n' + '='*60)
    print('MODEL 3 – Conditional GAN  (from course, mandatory)')
    print('='*60)
    train_loader, val_loader, val_ds = build_loaders()
    G = ConditionalGAN_G().to(DEVICE)
    D = ConditionalGAN_D().to(DEVICE)
    bce = nn.BCEWithLogitsLoss()
    t0  = time.time()
    g_losses, d_losses = [], []

    # Phase 1: Pre-train G with supervised cross-entropy (prevents early collapse)
    print('  Phase 1: Supervised pre-training of G...')
    opt_pre = torch.optim.Adam(G.parameters(), lr=2e-3)
    for ep in range(pretrain_epochs):
        G.train(); tl = 0
        for cond, seq in train_loader:
            cond, seq = cond.to(DEVICE), seq.to(DEVICE)
            tgt  = seq[:, 1:1+DATE_LEN]
            loss = F.cross_entropy(
                G(torch.randn(cond.size(0), NOISE_DIM, device=DEVICE), cond).reshape(-1, N_OUT),
                tgt.reshape(-1), ignore_index=PAD_IDX)
            opt_pre.zero_grad(); loss.backward(); opt_pre.step(); tl += loss.item()
        print(f'    Pretrain Ep {ep+1} | loss={tl/len(train_loader):.4f}  ({time.time()-t0:.0f}s)')

    # Phase 2: Adversarial fine-tuning
    print('  Phase 2: Adversarial fine-tuning...')
    opt_G = torch.optim.Adam(G.parameters(), lr=5e-5, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    for ep in range(adv_epochs):
        G.train(); D.train(); gl = dl = 0
        for cond, seq in train_loader:
            cond, seq = cond.to(DEVICE), seq.to(DEVICE)
            B = cond.size(0)
            real_seq = seq[:, 1:1+DATE_LEN]
            noise    = torch.randn(B, NOISE_DIM, device=DEVICE)
            fake_ids = G(noise, cond).detach().argmax(-1)
            rl = torch.ones(B, 1, device=DEVICE) * 0.9
            fl = torch.full((B, 1), 0.1, device=DEVICE)
            dloss = (bce(D(cond, real_seq), rl) + bce(D(cond, fake_ids), fl)) / 2
            opt_D.zero_grad(); dloss.backward(); opt_D.step()
            fake_ids = G(torch.randn(B, NOISE_DIM, device=DEVICE), cond).argmax(-1)
            gloss = bce(D(cond, fake_ids), torch.ones(B, 1, device=DEVICE))
            opt_G.zero_grad(); gloss.backward(); opt_G.step()
            gl += gloss.item(); dl += dloss.item()
        g_losses.append(gl / len(train_loader))
        d_losses.append(dl / len(train_loader))
        print(f'    Adv Ep {ep+1} | G={g_losses[-1]:.4f}  D={d_losses[-1]:.4f}  ({time.time()-t0:.0f}s)')

    torch.save(G.state_dict(), Path(__file__).parent / 'gan_G_weights.pt')
    torch.save(D.state_dict(), Path(__file__).parent / 'gan_D_weights.pt')
    sc = batch_eval(G, val_ds, 'gan')
    print(f'  GAN | ALL={sc["all"]:.1%} day={sc["day"]:.1%} month={sc["month"]:.1%} '
          f'leap={sc["leap"]:.1%} decade={sc["decade"]:.1%}')
    return g_losses, d_losses


# ═══════════════════════════════════════════════════════════════════════════════
def train_transformer(epochs: int = 8):
    print('\n' + '='*60)
    print('MODEL 4 – Transformer Seq2Seq  (outside course)')
    print('='*60)
    train_loader, val_loader, val_ds = build_loaders()
    model = TransformerDateGen().to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    t0 = time.time()
    train_losses, val_losses = [], []

    for ep in range(epochs):
        model.train(); tl = 0
        for cond, seq in train_loader:
            cond, seq = cond.to(DEVICE), seq.to(DEVICE)
            logits = model(cond, seq[:, :-1])
            loss   = F.cross_entropy(logits.reshape(-1, N_OUT),
                                     seq[:, 1:].reshape(-1), ignore_index=PAD_IDX)
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item()
        sched.step()
        model.eval(); vl = 0
        with torch.no_grad():
            for cond, seq in val_loader:
                cond, seq = cond.to(DEVICE), seq.to(DEVICE)
                vl += F.cross_entropy(model(cond, seq[:, :-1]).reshape(-1, N_OUT),
                                      seq[:, 1:].reshape(-1), ignore_index=PAD_IDX).item()
        train_losses.append(tl / len(train_loader))
        val_losses.append(vl / len(val_loader))
        print(f'  Ep {ep+1:02d}/{epochs} | train={train_losses[-1]:.4f}  val={val_losses[-1]:.4f}  ({time.time()-t0:.0f}s)')

    torch.save(model.state_dict(), Path(__file__).parent / 'transformer_weights.pt')
    sc = batch_eval(model, val_ds, 'transformer')
    print(f'  Transformer | ALL={sc["all"]:.1%} day={sc["day"]:.1%} month={sc["month"]:.1%} '
          f'leap={sc["leap"]:.1%} decade={sc["decade"]:.1%}')
    return train_losses, val_losses


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',  default='all',
                        choices=['all', 'mlp', 'vae', 'gan', 'transformer'])
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override epoch count for the selected model')
    args = parser.parse_args()

    if args.model in ('all', 'mlp'):
        train_mlp(epochs=args.epochs or 15)
    if args.model in ('all', 'vae'):
        train_vae(epochs=args.epochs or 10)
    if args.model in ('all', 'gan'):
        train_gan(pretrain_epochs=args.epochs or 3, adv_epochs=2)
    if args.model in ('all', 'transformer'):
        train_transformer(epochs=args.epochs or 8)

    print('\nAll done. Weights saved to model/')
