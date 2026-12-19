"""AngelSlim EAGLE-3, with the target embedding, rotary table and group-64 weights."""
from contextlib import contextmanager
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from ..gaia_qwen3.int4 import Int4Linear
from ..gaia_qwen3.prefill import embeddings


class Eagle3:
    def __init__(self, model, capacity, cache_dir=".model-cache/hub"):
        path = Path(snapshot_download("AngelSlim/Qwen3-4B_eagle3", cache_dir=cache_dir,
                    revision="fd331e59626c8e95c392381a16ee59d518727fbb"))
        self.net = model.model
        self.positions = torch.arange(capacity, device="cuda")
        self.kv = torch.zeros(2, 8, capacity, 128, device="cuda", dtype=torch.half)
        with safe_open(path/"model.safetensors", framework="pt") as f:
            mapping = f.get_tensor("d2t")+torch.arange(32000)
            if not torch.equal(mapping, f.get_tensor("t2d").nonzero().flatten()):
                raise ValueError("Invalid EAGLE-3 vocabulary mapping")
            self.mapping = mapping.cuda()
            for name in f.keys():
                if not name.endswith(".weight"):
                    continue
                weight = f.get_tensor(name)
                key = name.split(".")[-2]
                if key == "norm":
                    key = "norm_weight"
                proj = (Int4Linear(weight) if weight.ndim == 2
                        else weight.to("cuda", torch.half))
                setattr(self, key, proj)

    @contextmanager
    def features(self):
        # Input to target layers 2,18,33 includes both residual branches.
        parts, fused = [], []

        def tap(module, args):
            parts.append(args[0])
            if len(parts) == 3:
                fused.append(self.fc(torch.cat(parts, -1)).clone())
                parts.clear()

        hooks = [self.net.layers[i].input_layernorm.register_forward_pre_hook(tap)
                 for i in (2, 18, 33)]
        try:
            yield fused
        finally:
            for hook in hooks:
                hook.remove()

    @staticmethod
    def norm(x, weight):
        return F.rms_norm(x.float(), (2560,), eps=1e-6).half()*weight

    def attend(self, hidden, ids, pos, *, project_only=False):
        x = torch.cat((self.norm(embeddings(self.net, ids), self.input_layernorm),
                       self.norm(hidden, self.hidden_norm)), -1)
        shape = (1, len(pos), -1, 128)
        key = self.k_proj(x).view(shape).transpose(1, 2)
        val = self.v_proj(x).view(shape).transpose(1, 2)
        q = key if project_only else self.q_proj(x).view(shape).transpose(1, 2)
        q, key = apply_rotary_pos_emb(q, key, *self.net.rotary_emb(x, pos[None]))
        self.kv[0].index_copy_(1, pos, key[0])
        self.kv[1].index_copy_(1, pos, val[0])
        if project_only:
            return
        mask = self.positions <= pos[-1]
        out = F.scaled_dot_product_attention(q.view(1, 8, 4, 128), self.kv[0:1],
                                             self.kv[1:2], attn_mask=mask[None, :])
        h = hidden + self.o_proj(out.reshape(1, 1, -1))
        x = self.norm(h, self.post_attention_layernorm)
        return h + self.down_proj(F.silu(self.gate_proj(x))*self.up_proj(x))

    def seed(self, fused, ids, prefix=0, features=None):
        # Paged prefill runs one extra, noncommitting probe of the final chunk.
        if len(fused)>1 and sum(t.size(1) for t in fused)>ids.size(1):
            del fused[-2]
        # The first changed token also changes the preceding draft KV row.
        if prefix:
            self.attend(features[:, prefix-1:prefix].to(ids.device), ids[:, :1],
                        self.positions[prefix-1:prefix], project_only=True)
        offset = 0
        for h in fused:
            start = prefix + offset
            if features is not None:
                features[:, start:start+h.size(1)].copy_(h)
            following = ids[:, offset+1:offset+1+h.size(1)]
            n = following.size(1)
            if n:
                self.attend(h[:, :n], following, self.positions[start:start+n], project_only=True)
            offset += h.size(1)
        if offset != ids.size(1):
            raise ValueError("Draft prefill requires the entire prefix")
        return fused[-1][:, -1:].clone()

    def propose(self, hidden, current, pos, temperature):
        tokens, probs = [current], []
        for j in range(3):
            hidden = self.attend(hidden, tokens[-1], pos[j:j+1])
            logits = self.lm_head(self.norm(hidden, self.norm_weight)).flatten()
            if temperature:
                q = (logits.float()/temperature).softmax(0)
                pick = (q/torch.empty_like(q).exponential_()).argmax()
                probs.append(q)
            else:
                pick = logits.argmax()
            tokens.append(self.mapping.index_select(0, pick.view(1)).view(1, 1))
        return torch.cat(tokens, 1), probs
