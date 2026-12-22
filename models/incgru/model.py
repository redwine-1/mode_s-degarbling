"""
Ind-CGRU for space-based ADS-B signal separation (single antenna).

Follows: Li & Bi, "Independently convolutional gated recurrent neural unit for
space-based ADS-B signal separation with single antenna",
EURASIP J. Adv. Signal Process. (2023) 2023:127.
Encoder/decoder follow Conv-TasNet (Luo & Mesgarani, 2019), as the paper states.

Adaptation to complex baseband (deviation from the paper, which uses a real
signal x in R^{1xL}): the encoder takes I/Q as 2 input channels and the decoder
outputs 2 channels per source, recombined into a complex signal. Everything
between encoder and decoder is unchanged.

Choices where the paper is silent (documented):
  * Ind-CRNN input convolution kernel size: rnn_kernel_size=3 (paper gives none;
    kernel_size=1 would reduce the model to a plain Ind-RNN).
  * Bottleneck 1x1 conv C -> C' before segmentation, so dual-path output is
    C' x N x P (as stated in Sec. 3.2) while keeping residual connections valid.
  * Encoder output normalised with gLN before the bottleneck (Conv-TasNet).
  * Encoder/decoder without bias (Conv-TasNet: w = xU, x_hat = wV).
  * Ordering after the dual-path stack follows the text (Overlap-Add -> 1x1 1D
    Conv), not the "2D Conv" drawn in Fig. 1.
"""
from itertools import permutations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Ind-CGRU cell  (Eq. 1-4, Fig. 3)
# ----------------------------------------------------------------------------
class IndCGRUCell(nn.Module):
    """
    Recurrent part of the Ind-CGRU. The convolutional input terms (w * x_t + b)
    are pre-computed outside the loop and passed in as w_x_t.

        z_t     = sigmoid(w_z * x_t + u_z ⊙ h_{t-1} + b_z)          (1)
        r_t     = ReLU   (w_r * x_t + u_r ⊙ h_{t-1} + b_r)          (2)
        h~_t    = tanh   (w_h * x_t + r_t ⊙ h_{t-1} + b_h)          (3) tanh per Fig. 3
        h_t     = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ h~_t                  (4)
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        # Independent recurrent weights (Hadamard product). Only z and r have one.
        self.u_z = nn.Parameter(torch.empty(hidden_size))
        self.u_r = nn.Parameter(torch.empty(hidden_size))
        nn.init.uniform_(self.u_z, -0.1, 0.1)
        nn.init.uniform_(self.u_r, -0.1, 0.1)

    def forward(self, w_x_t, h_prev):
        x_z, x_r, x_h = torch.split(w_x_t, self.hidden_size, dim=1)
        z_t = torch.sigmoid(x_z + self.u_z * h_prev)
        r_t = F.relu(x_r + self.u_r * h_prev)
        h_tilde = torch.tanh(x_h + r_t * h_prev)
        return (1 - z_t) * h_prev + z_t * h_tilde


class BidirectionalIndCGRU(nn.Module):
    """Bidirectional Ind-CGRU. Input/Output: (Batch, Channels, SeqLen)."""

    def __init__(self, input_size, hidden_size, kernel_size=3):
        super().__init__()
        self.hidden_size = hidden_size
        pad = kernel_size // 2
        # Convolution replaces matrix multiplication (Ind-CRNN); gives w*x_t + b
        # for all three gates and all timesteps at once.
        self.conv_forward = nn.Conv1d(input_size, 3 * hidden_size, kernel_size, padding=pad)
        self.conv_backward = nn.Conv1d(input_size, 3 * hidden_size, kernel_size, padding=pad)
        self.cell_forward = IndCGRUCell(hidden_size)
        self.cell_backward = IndCGRUCell(hidden_size)

    def forward(self, x):
        B, _, L = x.size()
        wf_x = self.conv_forward(x)
        wb_x = self.conv_backward(x)

        h_f = x.new_zeros(B, self.hidden_size)
        h_b = x.new_zeros(B, self.hidden_size)
        out_f, out_b = [], []

        for t in range(L):
            h_f = self.cell_forward(wf_x[:, :, t], h_f)
            out_f.append(h_f)
            h_b = self.cell_backward(wb_x[:, :, L - 1 - t], h_b)
            out_b.append(h_b)
        out_b.reverse()

        out_f = torch.stack(out_f, dim=-1)
        out_b = torch.stack(out_b, dim=-1)
        return torch.cat([out_f, out_b], dim=1)  # (B, 2*hidden, L)


# ----------------------------------------------------------------------------
# Dual-path Ind-CGRU block  (Fig. 2)
# ----------------------------------------------------------------------------
class DualPathBlock(nn.Module):
    """
    intra: Ind-CGRU -> 1x1 Conv -> LayerNorm -> + input
    inter: Ind-CGRU -> 1x1 Conv -> LayerNorm -> + input
    """

    def __init__(self, feature_dim, hidden_dim, rnn_kernel_size=3):
        super().__init__()
        self.intra_rnn = BidirectionalIndCGRU(feature_dim, hidden_dim, rnn_kernel_size)
        self.intra_linear = nn.Conv1d(2 * hidden_dim, feature_dim, 1)
        # GroupNorm with 1 group = layer norm over channels and time (as in DPRNN)
        self.intra_norm = nn.GroupNorm(1, feature_dim, eps=1e-8)

        self.inter_rnn = BidirectionalIndCGRU(feature_dim, hidden_dim, rnn_kernel_size)
        self.inter_linear = nn.Conv1d(2 * hidden_dim, feature_dim, 1)
        self.inter_norm = nn.GroupNorm(1, feature_dim, eps=1e-8)

    def forward(self, x):
        # x: (B, C', N, P)
        B, C, N, P = x.size()

        # Intra-chunk: sequences of length N, one per chunk
        intra = x.permute(0, 3, 1, 2).reshape(B * P, C, N)
        intra = self.intra_norm(self.intra_linear(self.intra_rnn(intra)))
        intra = intra.reshape(B, P, C, N).permute(0, 2, 3, 1)
        x = x + intra

        # Inter-chunk: sequences of length P, one per position within chunk
        inter = x.permute(0, 2, 1, 3).reshape(B * N, C, P)
        inter = self.inter_norm(self.inter_linear(self.inter_rnn(inter)))
        inter = inter.reshape(B, N, C, P).permute(0, 2, 1, 3)
        return x + inter


# ----------------------------------------------------------------------------
# Full separation network  (Fig. 1)
# ----------------------------------------------------------------------------
class IndCGRUSeparationNetwork(nn.Module):
    def __init__(self, num_sources=2, K=4, C=256, N=180, C_prime=128,
                 num_blocks=6, rnn_kernel_size=3):
        super().__init__()
        self.num_sources = num_sources
        self.K = K
        self.stride = K // 2          # Sec. 3.1: stride K/2
        self.C = C
        self.N = N
        self.chunk_stride = N // 2    # Sec. 3.1: chunk stride N/2

        # 1. Encoder (linear, no bias: w = xU). 2 input channels = I and Q.
        self.encoder = nn.Conv1d(2, C, kernel_size=K, stride=self.stride,
                                 padding=K // 2, bias=False)

        # 2. Separation network
        self.enc_norm = nn.GroupNorm(1, C, eps=1e-8)     # gLN on encoder output
        self.bottleneck = nn.Conv1d(C, C_prime, 1)       # C -> C'
        self.dual_path_blocks = nn.ModuleList([
            DualPathBlock(C_prime, C_prime, rnn_kernel_size) for _ in range(num_blocks)
        ])
        self.mask_conv = nn.Conv1d(C_prime, num_sources * C, 1)  # C' -> i*C

        # 3. Decoder (linear, no bias: x_hat = wV). 2 output channels = I and Q.
        self.decoder = nn.ConvTranspose1d(C, 2, kernel_size=K, stride=self.stride,
                                          padding=K // 2, bias=False)

    def _segment(self, x):
        # (B, C, M) -> (B, C, N, P), zero-padded at the end if not divisible
        M = x.size(-1)
        if M < self.N:
            pad = self.N - M
        else:
            pad = (self.chunk_stride - (M - self.N) % self.chunk_stride) % self.chunk_stride
        x = F.pad(x, (0, pad))
        x = x.unfold(-1, self.N, self.chunk_stride)          # (B, C, P, N)
        return x.permute(0, 1, 3, 2).contiguous(), pad

    def _overlap_add(self, x, pad):
        # (B, C, N, P) -> (B, C, M)
        B, C, N, P = x.size()
        x = x.reshape(B * C, N, P)                           # fold expects (B, C*k, L)
        out = F.fold(x,
                     output_size=(1, (P - 1) * self.chunk_stride + N),
                     kernel_size=(1, N),
                     stride=(1, self.chunk_stride))
        out = out.reshape(B, C, -1)
        if pad > 0:
            out = out[..., :-pad]
        return out

    def forward(self, x):
        """
        x:      complex mixture, (B, T) or (B, 1, T)
        return: complex separated signals, (B, num_sources, T)
        """
        if x.dim() == 3:
            x = x.squeeze(1)
        T = x.size(-1)
        x = torch.stack([x.real, x.imag], dim=1)             # (B, 2, T)

        # Encoder
        x_enc = self.encoder(x)                              # (B, C, M)
        M = x_enc.size(-1)

        # Separation network
        y = self.bottleneck(self.enc_norm(x_enc))            # (B, C', M)
        y, pad = self._segment(y)                            # (B, C', N, P)
        for block in self.dual_path_blocks:
            y = block(y)
        y = self._overlap_add(y, pad)                        # (B, C', M)
        masks = self.mask_conv(y)                            # (B, i*C, M)
        masks = torch.sigmoid(masks.view(x.size(0), self.num_sources, self.C, M))

        # Decoder (Eq. 5): x¨ = Dconv(x_k ⊙ Sigmoid(x'_t))
        outs = []
        for i in range(self.num_sources):
            d = self.decoder(x_enc * masks[:, i])            # (B, 2, ~T)
            d = F.pad(d, (0, max(0, T - d.size(-1))))[..., :T]
            d = d.float()                                    # complex needs fp32 under AMP
            outs.append(torch.complex(d[:, 0], d[:, 1]))     # (B, T) complex
        return torch.stack(outs, dim=1)                      # (B, num_sources, T)


# ----------------------------------------------------------------------------
# Loss: negative complex SI-SDR, optionally permutation-invariant
# ----------------------------------------------------------------------------
def si_sdr_complex(est, ref, eps=1e-8):
    """
    Complex SI-SDR over the last dimension. est, ref: (..., T) complex.
    The complex scale alpha absorbs gain and a constant phase rotation;
    time-varying phase errors are still penalised.
    """
    ref_power = ref.abs().pow(2).sum(-1, keepdim=True)
    alpha = (est * ref.conj()).sum(-1, keepdim=True) / (ref_power + eps)
    s_target = alpha * ref
    e_noise = est - s_target
    return 10 * torch.log10((s_target.abs().pow(2).sum(-1) + eps) /
                            (e_noise.abs().pow(2).sum(-1) + eps))


def neg_si_sdr_loss(est, ref, pit=True):
    """
    est, ref: (B, S, T) complex.
    pit=True : best permutation per example (needed if sources can arrive together).
    pit=False: fixed order (fine if source 1 always arrives first).
    Returns scalar loss and per-example SI-SDR (B,) in dB.
    """
    if not pit:
        per_example = si_sdr_complex(est, ref).mean(dim=1)
    else:
        scores = [si_sdr_complex(est[:, list(p)], ref).mean(dim=1)
                  for p in permutations(range(est.size(1)))]
        per_example = torch.stack(scores, dim=1).max(dim=1).values
    return -per_example.mean(), per_example


# ----------------------------------------------------------------------------
# Training setup (Sec. 4.1) and example usage
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    batch_size = 6           # Sec. 4.1
    signal_length = 16000    # example ADS-B length

    model = IndCGRUSeparationNetwork(num_sources=2, K=4, C=256, N=180,
                                     C_prime=128, num_blocks=6)

    # Adam, lr 1e-3; divide lr by 10 if val loss doesn't decrease for 3 epochs
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=3)

    mixture = torch.randn(batch_size, signal_length, dtype=torch.complex64)
    targets = torch.randn(batch_size, 2, signal_length, dtype=torch.complex64)

    est = model(mixture)
    loss, _ = neg_si_sdr_loss(est, targets)
    loss.backward()
    optimizer.step()
    # after each epoch: scheduler.step(val_loss)

    print(f"Input:  {tuple(mixture.shape)}")
    print(f"Output: {tuple(est.shape)}  (Batch, Num_Sources, Signal_Length)")
    print(f"Loss:   {loss.item():.3f}")
    print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")