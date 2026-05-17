"""
models.py  –  All four model architectures for DSAI 490 Assignment 2.

Models
------
1. MLPDateGen          – MLP baseline (outside course)
2. ConditionalVAE      – Conditional VAE (from course)
3. ConditionalGAN      – Conditional GAN / Generator (from course, mandatory)
4. TransformerDateGen  – Transformer Seq2Seq (outside course)
"""

import torch
import torch.nn as nn
from vocab import (N_COND, N_OUT, PAD_IDX, SOS_IDX, EOS_IDX,
                   DATE_LEN, IDX2OUT, seq_to_date)


# ════════════════════════════════════════════════════════════════════════════
# 1. MLP Baseline
# ════════════════════════════════════════════════════════════════════════════
class MLPDateGen(nn.Module):
    """
    Predicts all DATE_LEN output characters in a single forward pass.
    No recurrence – fastest model at inference time.

    Architecture:
        Cond embeddings (4 × cond_dim) → 3-layer MLP → DATE_LEN × N_OUT logits
    """
    def __init__(self, cond_dim: int = 32, hidden: int = 256):
        super().__init__()
        self.cond_emb = nn.Embedding(N_COND, cond_dim)
        self.net = nn.Sequential(
            nn.Linear(4 * cond_dim, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden),        nn.GELU(),
            nn.Linear(hidden, DATE_LEN * N_OUT),
        )

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        """cond: (B, 4) → logits (B, DATE_LEN, N_OUT)"""
        x = self.cond_emb(cond).view(cond.size(0), -1)
        return self.net(x).view(-1, DATE_LEN, N_OUT)

    @torch.no_grad()
    def generate(self, cond_vec: torch.Tensor) -> str:
        self.eval()
        logits = self.forward(cond_vec.unsqueeze(0))
        ids    = logits.argmax(-1).squeeze(0).tolist()
        return ''.join(IDX2OUT.get(i, '?') for i in ids
                       if IDX2OUT.get(i, '') not in ('<PAD>', '<SOS>', '<EOS>'))


# ════════════════════════════════════════════════════════════════════════════
# 2. Conditional VAE
# ════════════════════════════════════════════════════════════════════════════
class ConditionalVAE(nn.Module):
    """
    Conditional Variational Autoencoder.
    At training time the encoder maps (condition, date) → (μ, σ) → z.
    At inference time z ~ N(0, I) is sampled and decoded auto-regressively.

    Architecture:
        Encoder  : cond MLP + GRU over date chars → μ, log_var
        Decoder  : z + cond → GRU hidden state → char-by-char logits
    Loss = cross-entropy (reconstruction) + β × KL divergence
    """
    LATENT_DIM = 32

    def __init__(self, cond_dim: int = 16, hidden: int = 64):
        super().__init__()
        LD = self.LATENT_DIM
        # Encoder
        self.enc_cond = nn.Sequential(nn.Embedding(N_COND, cond_dim),)
        self.enc_cf   = nn.Sequential(nn.Linear(4 * cond_dim, hidden), nn.ReLU())
        self.enc_oe   = nn.Embedding(N_OUT, cond_dim)
        self.enc_rnn  = nn.GRU(cond_dim, hidden, batch_first=True)
        self.fc_mu    = nn.Linear(2 * hidden, LD)
        self.fc_lv    = nn.Linear(2 * hidden, LD)
        # Decoder
        self.dec_ce   = nn.Embedding(N_COND, cond_dim)
        self.dec_oe   = nn.Embedding(N_OUT, cond_dim)
        self.dec_rnn  = nn.GRU(cond_dim + 4 * cond_dim, hidden, batch_first=True)
        self.dec_ih   = nn.Linear(LD, hidden)
        self.dec_fc   = nn.Linear(hidden, N_OUT)

    def _encode(self, cond, seq):
        c = self.enc_cf(self.enc_cond[0](cond).view(cond.size(0), -1))
        _, h = self.enc_rnn(self.enc_oe(seq))
        x = torch.cat([c, h.squeeze(0)], -1)
        return self.fc_mu(x), self.fc_lv(x)

    def _reparameterize(self, mu, lv):
        return mu + (0.5 * lv).exp() * torch.randn_like(mu)

    def _decode(self, z, cond, seq_in):
        B, T = seq_in.shape
        c  = self.dec_ce(cond).view(B, 1, -1).expand(-1, T, -1)
        x  = torch.cat([self.dec_oe(seq_in), c], -1)
        h0 = self.dec_ih(z).unsqueeze(0)
        out, _ = self.dec_rnn(x, h0)
        return self.dec_fc(out)

    def forward(self, cond, seq):
        mu, lv = self._encode(cond, seq)
        z      = self._reparameterize(mu, lv)
        logits = self._decode(z, cond, seq[:, :-1])
        return logits, mu, lv

    @torch.no_grad()
    def generate(self, cond_vec: torch.Tensor) -> str:
        self.eval()
        cond = cond_vec.unsqueeze(0)
        z    = torch.randn(1, self.LATENT_DIM)
        h    = self.dec_ih(z).unsqueeze(0)
        tokens = [SOS_IDX]
        for _ in range(DATE_LEN + 1):
            tok = torch.tensor([[tokens[-1]]])
            c   = self.dec_ce(cond).view(1, 1, -1)
            x   = torch.cat([self.dec_oe(tok), c], -1)
            out, h = self.dec_rnn(x, h)
            nxt = self.dec_fc(out)[0, -1].argmax().item()
            if nxt == EOS_IDX: break
            tokens.append(nxt)
        return seq_to_date(tokens)


# ════════════════════════════════════════════════════════════════════════════
# 3. Conditional GAN
# ════════════════════════════════════════════════════════════════════════════
NOISE_DIM = 32

class ConditionalGAN_G(nn.Module):
    """
    Generator: condition embedding + random noise → DATE_LEN character logits.
    MLP architecture (not RNN) avoids mode collapse on discrete sequences.
    Trained in two phases:
        Phase 1: Supervised cross-entropy pre-training (stable foundation).
        Phase 2: Adversarial fine-tuning against Discriminator.
    """
    def __init__(self, cond_dim: int = 16, hidden: int = 256):
        super().__init__()
        self.ce = nn.Embedding(N_COND, cond_dim)
        self.net = nn.Sequential(
            nn.Linear(4 * cond_dim + NOISE_DIM, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),                    nn.GELU(),
            nn.Linear(hidden, DATE_LEN * N_OUT),
        )

    def forward(self, noise: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """noise: (B, NOISE_DIM), cond: (B, 4) → logits (B, DATE_LEN, N_OUT)"""
        c = self.ce(cond).view(cond.size(0), -1)
        return self.net(torch.cat([c, noise], -1)).view(-1, DATE_LEN, N_OUT)

    @torch.no_grad()
    def generate(self, cond_vec: torch.Tensor) -> str:
        self.eval()
        noise  = torch.randn(1, NOISE_DIM)
        logits = self.forward(noise, cond_vec.unsqueeze(0))
        ids    = logits.argmax(-1).squeeze(0).tolist()
        return ''.join(IDX2OUT.get(i, '?') for i in ids
                       if IDX2OUT.get(i, '') not in ('<PAD>', '<SOS>', '<EOS>'))


class ConditionalGAN_D(nn.Module):
    """
    Discriminator: (condition, discrete date tokens) → real/fake logit.
    MLP-based for speed and stability.
    """
    def __init__(self, cond_dim: int = 16):
        super().__init__()
        self.ce = nn.Embedding(N_COND, cond_dim)
        self.oe = nn.Embedding(N_OUT, 8)
        self.net = nn.Sequential(
            nn.Linear(4 * cond_dim + DATE_LEN * 8, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 64),                           nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, cond: torch.Tensor, seq_ids: torch.Tensor) -> torch.Tensor:
        """seq_ids: (B, DATE_LEN) → score (B, 1)"""
        c = self.ce(cond).view(cond.size(0), -1)
        e = self.oe(seq_ids).view(cond.size(0), -1)
        return self.net(torch.cat([c, e], -1))


# ════════════════════════════════════════════════════════════════════════════
# 4. Transformer Seq2Seq
# ════════════════════════════════════════════════════════════════════════════
DM = 32   # model dimension (tiny for fast CPU training)

class TransformerDateGen(nn.Module):
    """
    Encoder-Decoder Transformer.
    Encoder: 4 condition tokens as source sequence (with sinusoidal PE).
    Decoder: auto-regressive char generation with causal mask + cross-attention.

    Architecture:
        Enc: 1 layer, 2 heads, FFN=64
        Dec: 1 layer, 2 heads, FFN=64
    Loss: cross-entropy with teacher forcing during training.
    """
    def __init__(self):
        super().__init__()
        self.ce = nn.Embedding(N_COND, 16)
        self.cp = nn.Linear(16, DM)
        self.oe = nn.Embedding(N_OUT, 16)
        self.op = nn.Linear(16, DM)
        enc_layer = nn.TransformerEncoderLayer(DM, 2, 64, dropout=0.0, batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(DM, 2, 64, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, 1)
        self.dec = nn.TransformerDecoder(dec_layer, 1)
        self.fc  = nn.Linear(DM, N_OUT)

    def _pe(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        pos = torch.arange(T, device=x.device).float().unsqueeze(1)
        i   = torch.arange(0, D, 2, device=x.device).float()
        pe  = torch.zeros(T, D, device=x.device)
        pe[:, 0::2] = torch.sin(pos / 10000 ** (i / D))
        pe[:, 1::2] = torch.cos(pos / 10000 ** (i / D))
        return x + pe.unsqueeze(0)

    def forward(self, cond: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        src  = self._pe(self.cp(self.ce(cond)))
        mem  = self.enc(src)
        mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1), device=tgt.device)
        t    = self._pe(self.op(self.oe(tgt)))
        d    = self.dec(t, mem, tgt_mask=mask)
        return self.fc(d)

    @torch.no_grad()
    def generate_batch(self, conds: torch.Tensor) -> list[str]:
        """Greedy batch decode. conds: (B, 4) → list[str]"""
        self.eval()
        B      = conds.size(0)
        tokens = torch.full((B, 1), SOS_IDX, dtype=torch.long, device=conds.device)
        done   = torch.zeros(B, dtype=torch.bool)
        results: list[list[int]] = [[] for _ in range(B)]
        for _ in range(DATE_LEN + 1):
            logits = self.forward(conds, tokens)
            nxt    = logits[:, -1].argmax(-1)
            for i in range(B):
                if not done[i]:
                    if nxt[i].item() == EOS_IDX:
                        done[i] = True
                    else:
                        results[i].append(nxt[i].item())
            if done.all(): break
            tokens = torch.cat([tokens, nxt.unsqueeze(1)], dim=1)
        return [''.join(IDX2OUT.get(x, '?') for x in r
                        if IDX2OUT.get(x, '') not in ('<PAD>', '<SOS>', '<EOS>'))
                for r in results]
