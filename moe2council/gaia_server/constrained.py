"""Use the shared byte grammar on uncaptured logits, including prompt row zero."""
import torch

from ..structured_output import JSONConstraint, TokenVocabulary


class Completion(JSONConstraint):
    # A root number can end here or continue with more digits (e.g. 1 vs 17).
    @property
    def complete(self):
        return self.can_stop and all(not stack or stack[0][0] == "ws" for stack in self.state)

    @property
    def can_stop(self):
        return () in self.state


def grammar(model, schema, budget):
    if not hasattr(model, "_json_vocabulary"):
        model._json_vocabulary = TokenVocabulary(model.tokenizer, model.config.vocab_size)
    return Completion(schema, model._json_vocabulary, budget)


def restrict(logits, allowed):
    # Graph outputs are replay buffers. Never write into them or the router's logits.
    ids = torch.as_tensor(allowed, device=logits.device, dtype=torch.long)
    return torch.full_like(logits, -torch.inf).index_copy_(-1, ids, logits.index_select(-1, ids))
