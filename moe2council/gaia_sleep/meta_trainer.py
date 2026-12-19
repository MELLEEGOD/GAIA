"""Teacher-forced context distillation with one frozen INT4 backbone."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class MetaTrainer:
    def __init__(self, model, net, lr=0.001):
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("Freeze the backbone before distillation")
        self.model, self.net = model, net.train()
        self.optimizer = torch.optim.AdamW(net.parameters(), lr=lr, foreach=False)

    def student(self, ids, adapters):
        model = self.model.model
        # Short native decode projections use borrowed, inference-only scratch.
        n = ids.size(1)
        h = model.embed_tokens(F.pad(ids, (0, max(0, 5-n))))
        rope = model.rotary_emb(h, torch.arange(h.size(1), device=h.device)[None])

        def block(x, layer, pair):
            def add(module, args, output):
                a, b = pair
                return output + (args[0] @ a.half().T) @ b.half().T
            handle = layer.mlp.down_proj.register_forward_hook(add) if pair else None
            try:
                return layer(x, position_embeddings=rope, use_cache=False)[0]
            finally:
                if handle:
                    handle.remove()

        for i, layer in enumerate(model.layers):
            if i < min(adapters):
                h = block(h, layer, None)
            else:
                h = checkpoint(block, h, layer, adapters.get(i), use_reentrant=False)
        return model.norm(h[:, :n])

    def step(self, examples):
        """Each example contains [1,T] context, query and target token tensors."""
        if not examples:
            raise ValueError("Empty microbatch")
        self.optimizer.zero_grad(set_to_none=True)
        loss = 0.
        for context, query, target in examples:
            if not query.size(1) or not target.size(1):
                raise ValueError("Expected query and target tokens")
            prefix = torch.cat((query, target[:, :-1]), 1)
            start = -target.size(1)
            with torch.no_grad():
                full = torch.cat((context, prefix), 1)
                h = self.model.model(input_ids=full, use_cache=False).last_hidden_state
                teacher = self.model.lm_head(h[0, start:]).float().log_softmax(-1)
                states = self.net.encode(self.model, context)
            student = self.student(prefix, self.net(states))
            logp = self.model.lm_head(student[0, start:]).float().log_softmax(-1)
            kl = F.kl_div(logp, teacher, log_target=True, reduction="batchmean")
            (kl / len(examples)).backward()
            loss += kl.item() / len(examples)
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        return loss, norm.item()
