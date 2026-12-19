"""Compose (A, B) factors without forming a dense down projection."""
import torch


def update_norm(a, b):
    a, b = a.float(), b.float()
    return ((a @ a.T) * (b.T @ b)).sum().clamp_min(0).sqrt()


def compress_to_rank(a, b, max_rank):
    if max_rank < 1:
        raise ValueError("Expected a positive rank cap")
    if len(a) <= max_rank:
        return a, b
    # Only the small core needs an SVD. CPU keeps long-history workspaces off GPU.
    qa, ra = torch.linalg.qr(a.T.cpu().float())
    qb, rb = torch.linalg.qr(b.cpu().float())
    u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    root = s[:max_rank].sqrt()
    return ((vh[:max_rank] @ qa.T) * root[:, None]).to(a), (
        (qb @ u[:, :max_rank]) * root).to(b)


def compose(chunks, scaling="unscaled", max_rank=None):
    chunks = list(chunks)
    if not chunks or scaling not in ("unscaled", "mean_scaled", "norm_preserving"):
        raise ValueError("Expected chunks and a supported scaling mode")
    a = torch.cat([x for x, _ in chunks])
    b = torch.cat([y for _, y in chunks], 1)
    if scaling == "mean_scaled":
        b = b / len(chunks)
    elif scaling == "norm_preserving":
        target = torch.stack([update_norm(*pair) for pair in chunks]).mean()
        norm = update_norm(a, b)
        if norm == 0 and target > 0:
            raise ValueError("Cancelling updates cannot be norm matched")
        b = (b.float() * (target / norm.clamp_min(1e-30))).to(b)
    return (a, b) if max_rank is None else compress_to_rank(a, b, max_rank)


@torch.inference_mode()
def emit_chunks(net, model, ids, chunk_size=256, scaling="unscaled", max_rank=None, checkpoint=None):
    if chunk_size < 1:
        raise ValueError("Expected positive chunk size")
    chunks = ids.split(chunk_size, dim=1)
    factors = {i: [] for i in net.layers}
    for chunk in chunks:
        if checkpoint:
            checkpoint()
        for i, pair in net(net.encode(model, chunk)).items():
            factors[i].append(tuple(t.cpu() for t in pair))
    return {i: compose(parts, scaling, max_rank) for i, parts in factors.items()}, len(chunks)
