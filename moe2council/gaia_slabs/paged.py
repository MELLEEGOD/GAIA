"""Batch-one Qwen3 GQA using a rotary-positioned FP16 circular window."""
import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from .flashlight import CpuFlashlightPredictor
from .store import NativeSlabStore
from ..gaia_qwen3 import prefill


class PagedKV(NativeSlabStore):
    def __init__(self, model, capacity, layout):
        super().__init__(model, capacity, layout)
        self.groups = model.config.num_attention_heads // self.heads
        phase = torch.arange(capacity)[:, None]*model.model.rotary_emb.inv_freq.cpu()
        self.rope = torch.cat((phase.cos(), phase.sin()), dim=1)
        self.positions = torch.arange(capacity, device="cuda")
        self.published = torch.zeros((), dtype=torch.long, device="cuda")
        a, w = layout.anchors, layout.window
        self.slots = torch.where(self.positions < a, self.positions, a+(self.positions-a)%w)
        self.predictor = CpuFlashlightPredictor(self)
        self.epoch = 0
        self.decoded = 0
        self.fresh = True
        self.head_dim = 128
        self.keys, self.values = self.local.unbind(1)

    def get_seq_length(self):
        return self.length

    def step_positions(self, count):
        self.check_stream()
        if count <= 0 or self.length + count > self.capacity:
            raise ValueError("Paged context capacity exceeded")
        return self.positions[self.length:self.length+count]

    def rewind(self, n):
        self.predictor.reset()
        super().rewind(n)
        self.epoch += 1
        self.decoded = 0
        self.fresh = True

    @torch.inference_mode()
    def flush(self, ring_id, *, keep=0):
        """Retire the active short-term context after a confirmed publication."""
        self.check_stream()
        self.rewind(0)
        # The pinned chart and spotlight staging area can still be DMA targets.
        self.stream.synchronize()
        self.discard(ring_id)
        self.chart[:, :, :, keep:].zero_()
        self.stage.zero_()
        self.local.zero_()
        self.spot.zero_()
        self.predictor.scratch.zero_()
        self.predictor.index.zero_()

    @torch.inference_mode()
    def readout(self, ids, *, conditioned=False, down=False):
        """Frozen final MLP input, skip and base output without appending any KV.

        A sleep probe streams one layer of the FP16 chart at a time. The empty
        prefix path uses the same attention, starting RoPE at zero.
        """
        self.check_stream()
        if ids.ndim != 2 or ids.size(0) != 1 or not 1 <= ids.size(1) <= 64:
            raise ValueError("Use one sleep probe of 1-64 tokens")
        return self._block(self.model, ids, prefix=self.length if conditioned else 0, down=down)

    def _block(self, backbone, ids, *, collect=False, probe=False, prefix=None, down=False,
               staged=None):
        net = backbone.model
        count = ids.size(1)
        start = self.length if prefix is None else prefix
        end = start + count
        pos = (staged.pos if staged is not None else
               self.step_positions(count) if prefix is None else
               torch.arange(start, end, device=ids.device))
        slots = self.slots[start:end]
        h = prefill.embeddings(net, ids)
        rope = net.rotary_emb(h, pos[None])
        width = min(end, self.local.size(3))
        spot = self.predictor.visible if prefix is None else None
        mask = None
        if staged is not None:
            # Leave the circular bank intact until verification. Each query
            # masks precisely those old slots its own prefix has evicted.
            spot = self.spot
            mask = staged.mask()
        elif count > 1:
            # Only slots written in this block can be in a query's future.
            if prefix is not None:
                times = torch.arange(end, device=ids.device)
            else:
                total = width + (0 if spot is None else spot.size(3))
                times = pos.new_full((total,), -1)
                times.index_copy_(0, slots, pos)
            mask = (times <= pos[:, None]).repeat_interleave(self.groups, dim=0)

        queries = None
        if staged is not None:
            queries = staged.queries
        elif collect:
            queries = torch.empty((self.layers, self.heads, self.groups, 128),
                                  device=h.device, dtype=torch.float32)
        for i, layer in enumerate(net.layers):
            attn = layer.self_attn
            x = layer.input_layernorm(h)
            shape = (1, count, -1, 128)
            q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
            if probe and i == 0:
                probes = torch.empty((count,self.heads,128), pin_memory=True, dtype=torch.float32)
                probes.copy_(k[0].transpose(0,1).float(), non_blocking=True)
            v = attn.v_proj(x).view(shape).transpose(1, 2)[0].contiguous()
            q, k = apply_rotary_pos_emb(q, k, *rope)
            k = k[0].contiguous()
            # Fold GQA into the query axis so SDPA never replicates K/V.
            q = q.view(1, self.heads, self.groups, count, 128).transpose(2, 3)
            q = q.reshape(1, self.heads, count*self.groups, 128)
            if staged is not None:
                queries[i].copy_(q[0].view(self.heads, count, self.groups, 128))
            elif collect:
                queries[i].copy_(q[0, :, -self.groups:])
            if staged is not None:
                staged.kv[i, 0].copy_(k)
                staged.kv[i, 1].copy_(v)
                bank = torch.cat((self.local[i], spot[i], staged.kv[i]), dim=2)
            elif prefix is not None:
                bank = torch.stack((k, v))
                if prefix:
                    history = self.chart[i, :, :, :prefix].to(h.device, non_blocking=True)
                    bank = torch.cat((history, bank), dim=2)
            else:
                if not probe:
                    self.arena.offload(self.chart, i, start, k, v)
                self.keys[i].index_copy_(1, slots, k)
                self.values[i].index_copy_(1, slots, v)
                bank = self.local[i, :, :, :width]
                if spot is not None:
                    bank = torch.cat((bank, spot[i]), dim=2)
            bias = mask
            if spot is not None and self.predictor.tail is not None:
                bank, bias = self.predictor.tail.augment(i, bank, mask)
                bias = bias.to(q.dtype)
            out = scaled_dot_product_attention(q, bank[0:1], bank[1:2], attn_mask=bias)
            out = out.view(1, self.heads, count, self.groups, 128).transpose(1, 2)
            h = h + attn.o_proj(out.reshape(1, count, -1))
            x = layer.post_attention_layernorm(h)
            if prefix is not None and i == self.layers - 1:
                if down:
                    mlp = layer.mlp
                    z = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
                    return z[0], h[0], mlp.down_proj.forward(z)[0].clone()
                # Bypass the final residual hook. Sleep adds its trainable
                # factors at precisely this point, before the FP16 skip.
                return x[0], h[0], layer.mlp.forward(x)[0]
            h = h + layer.mlp(x)
        if not probe and staged is None:
            self.length = end
        return (probes if probe else h), queries

    def forward_paged(self, backbone, ids, positions, keep, *, collect_hidden=None):
        n = ids.size(1)
        expected = self.step_positions(n)
        if (ids.size(0) != 1 or positions.shape != expected.shape
                or (positions.data_ptr() != expected.data_ptr() and not torch.equal(expected, positions))):
            raise ValueError("Paged KV requires a single append-only sequence")
        predictor = self.predictor
        outputs = []

        def append(block, collect=False, fast=False):
            if fast and block.size(1) >= 5:
                h, query = prefill.block(backbone, self, block), None
            else:
                h, query = self._block(backbone, block, collect=collect)
            if collect_hidden is not None:
                collect_hidden(h, self.length-block.size(1)-(end-n))
            rows = keep - (end-self.length)
            if rows > 0:
                outputs.append(backbone.lm_head(backbone.model.norm(h[:, -rows:])))
            return query

        end = self.length+n
        if self.fresh or n > 1:
            predictor.publish()
            # Probe just the final prompt rows to obtain real post-RoPE queries.
            # Replay those rows with the illuminated pages before token one.
            tail = min(32, n)
            fast = (predictor.visible is None and predictor.pending is None
                    and prefill.enabled(backbone, n-tail))
            for block in ids[:, :n-tail].split(prefill.chunks(n-tail, fast), dim=1):
                if block.size(1):
                    append(block, fast=fast)
                    if fast:
                        predictor.index_prefix()
            first, stop = predictor.candidates()
            if stop > first:
                predictor.publish(wait=True)
                probes, query = self._block(backbone, ids[:, -tail:], collect=True, probe=True)
                predictor.submit(query, probes)
                predictor.publish(wait=True)
            append(ids[:, -tail:])
            self.decoded = 0
            self.fresh = False
        else:
            predictor.publish()
            self.decoded += 1
            refresh = self.decoded % self.layout.refresh == 0 and predictor.pending is None
            query = append(ids, collect=refresh)
            if refresh:
                predictor.submit(query)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
