"""CPU Llama training with the native tape. Run with PYTHONPATH=python.

Change the dimensions and feed your own token IDs in the caller.
The C library owns the graph, parameters and optimizer state.
"""
from notorch import Notorch


class Llama:
    def __init__(self, tape, *, vocab=64, width=32, hidden=64, heads=4, layers=2):
        if heads < 1 or width % (2 * heads) or layers < 1:
            raise ValueError("expected layers and even-sized attention heads")
        self.tape = tape
        self.head_dim = width // heads
        self.params = {}

        def param(name, *dims, decay=True):
            weight = tape.parameter(name, *dims, decay=decay)
            self.params[name] = weight
            return weight

        self.emb = param("tok_embeddings.weight", vocab, width, decay=False)
        self.blocks = []
        for i in range(layers):
            prefix = f"layers.{i}."
            self.blocks.append((
                param(prefix + "attn_norm.weight", width, decay=False),
                *(param(prefix + f"attn.c_{k}.weight", width, width)
                  for k in ("q", "k", "v", "proj")),
                param(prefix + "ffn_norm.weight", width, decay=False),
                param(prefix + "ffn.gate_proj.weight", hidden, width),
                param(prefix + "ffn.up_proj.weight", hidden, width),
                param(prefix + "ffn.down_proj.weight", width, hidden),
            ))
        self.norm = param("norm.weight", width, decay=False)
        self.output = param("output.weight", vocab, width)

    def forward(self, ids):
        t = self.tape
        h = t.embedding(self.emb, ids)
        for norm, wq, wk, wv, wo, ff_norm, gate, up, down in self.blocks:
            x = t.rmsnorm(h, norm)
            q = t.rope_neox(t.linear(wq, x), self.head_dim)
            k = t.rope_neox(t.linear(wk, x), self.head_dim)
            v = t.linear(wv, x)
            h = t.add(h, t.linear(wo, t.attention(q, k, v, self.head_dim)))
            x = t.rmsnorm(h, ff_norm)
            ff = t.swiglu(t.linear(gate, x), t.linear(up, x))
            h = t.add(h, t.linear(down, ff))
        return t.linear(self.output, t.rmsnorm(h, self.norm))

    def step(self, tokens, lr=0.001, *, optimizer="chuck"):
        t = self.tape
        if optimizer not in ("chuck", "adamw"):
            raise ValueError("expected chuck or adamw")
        logits = self.forward(tokens[:-1])
        loss = t.cross_entropy(logits, tokens[1:])
        t.backward(loss)
        if optimizer == "chuck":
            t.clip_grad_norm(1.0)
            t.chuck(lr)
        else:
            t.adamw(lr, weight_decay=0.01)
        value = t.values(loss)[0]
        t.zero_grad()
        return value


if __name__ == "__main__":
    ids = [2, 7, 5, 12, 7, 6, 32, 13, 2]
    with Notorch().training(seed=42) as tape:
        model = Llama(tape)
        for step in range(3):
            print(f"step {step + 1}   loss {model.step(ids):.7f}")
