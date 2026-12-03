"""LOCAL_TEST_ONLY stand-in for icefall `scaling` (pure torch; same class/function names as upstream f8c8578).
Not icefall code: just enough surface (class name, Function signature, Swoosh forwards) to exercise the wrapper."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def SwooshLForward(x):
    x_offset = x - 4.0
    log_sum = (1.0 + x_offset.exp()).log().to(x.dtype)
    log_sum = torch.where(log_sum == float("inf"), x_offset, log_sum)
    return log_sum - 0.08 * x - 0.035


def SwooshRForward(x):
    x_offset = x - 1.0
    log_sum = (1.0 + x_offset.exp()).log().to(x.dtype)
    log_sum = torch.where(log_sum == float("inf"), x_offset, log_sum)
    return log_sum - 0.08 * x - 0.313261687


class ActivationDropoutAndLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, activation, dropout_p, dropout_shared_dim):
        ctx.activation = activation
        ctx.save_for_backward(x, weight, bias)
        f = {"SwooshL": SwooshLForward, "SwooshR": SwooshRForward}[activation]
        return F.linear(f(x), weight, bias)

    @staticmethod
    def backward(ctx, g):
        x, weight, bias = ctx.saved_tensors
        f = {"SwooshL": SwooshLForward, "SwooshR": SwooshRForward}[ctx.activation]
        with torch.enable_grad():
            xr = x.detach().requires_grad_(True)
            wr = weight.detach().requires_grad_(True)
            br = None if bias is None else bias.detach().requires_grad_(True)
            out = F.linear(f(xr), wr, br)
            ins = [xr, wr] + ([br] if br is not None else [])
            gr = torch.autograd.grad(out, ins, g)
        return gr[0], gr[1], (gr[2] if br is not None else None), None, None, None


class ActivationDropoutAndLinear(nn.Module):
    def __init__(self, in_channels, out_channels, bias=True, activation="SwooshL", dropout_p=0.0,
                 dropout_shared_dim=-1):
        super().__init__()
        l = nn.Linear(in_channels, out_channels, bias=bias)
        self.weight = l.weight
        self.register_parameter("bias", l.bias)
        self.activation, self.dropout_p, self.dropout_shared_dim = activation, dropout_p, dropout_shared_dim

    def forward(self, x):
        if not self.training:
            f = {"SwooshL": SwooshLForward, "SwooshR": SwooshRForward}[self.activation]
            return F.linear(f(x), self.weight, self.bias)
        return ActivationDropoutAndLinearFunction.apply(x, self.weight, self.bias, self.activation,
                                                        float(self.dropout_p), self.dropout_shared_dim)
