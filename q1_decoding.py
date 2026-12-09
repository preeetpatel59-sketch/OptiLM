import functools
import itertools
import math
from collections import Counter, deque

import torch
import torch.nn as nn
import torch.nn.functional as F


def _raise(message):
    raise ValueError(message)


def _require(condition, message):
    return condition or _raise(message)


def _device_of(model):
    return next(itertools.chain(model.parameters(), model.buffers())).device


def _last(iterator):
    return deque(iterator, maxlen=1)[0]


@torch.no_grad()
def next_token_logits(model, prefix_ids):
    ids = torch.as_tensor(list(map(int, prefix_ids)), dtype=torch.long, device=_device_of(model))
    return model(ids.unsqueeze(0))[0, -1].float()


def _reject(prefix, budget):
    return _require(len(prefix) <= budget, "prefix does not leave room for the requested continuation") and prefix


def _left_truncate(prefix, budget):
    return prefix[len(prefix) - min(len(prefix), budget):]


_OVERFLOW_POLICIES = {"reject": _reject, "left_truncate": _left_truncate}


def prepare_prefix(prefix_ids, max_new_tokens, context_limit, overflow_policy="reject"):
    handler = _OVERFLOW_POLICIES.get(overflow_policy) or _raise(f"unknown overflow policy {overflow_policy!r}")
    budget = context_limit - max_new_tokens
    _require(budget >= 1, "max_new_tokens leaves no room for a prompt")
    prefix = list(map(int, prefix_ids))
    return list(handler(prefix, budget))


def _renormalise(masses):
    return masses / masses.sum()


def _restrict_top_k(probs, k):
    n = probs.numel()
    kept = min(k or n, n)
    threshold = probs.kthvalue(n - kept + 1).values
    strictly_above = probs > threshold
    quota = kept - strictly_above.sum()
    tied = probs == threshold
    keep = strictly_above | (tied & (tied.cumsum(0) <= quota))
    return _renormalise(probs * keep)


def _restrict_top_p(probs, p):
    def halve(bounds, _):
        lo, hi = bounds
        mid = (lo + hi) / 2
        reaches = (probs * (probs >= mid)).sum() >= p
        return torch.where(reaches, mid, lo), torch.where(reaches, hi, mid)

    lo, _ = functools.reduce(halve, range(64), (probs.new_zeros(()), probs.max() * 2))
    cutoff = torch.where(probs >= lo, probs, torch.full_like(probs, float("inf"))).min()
    keep = (probs >= cutoff) | torch.tensor(p >= 1.0, device=probs.device)
    return _renormalise(probs * keep)


def filtered_probs(logits, temperature=1.0, top_k=None, top_p=1.0):
    _require(temperature > 0, "temperature must be positive")
    _require(top_k is None or top_k >= 1, "top_k must be at least 1")
    _require(0 < top_p <= 1, "top_p must lie in (0, 1]")
    scaled = torch.as_tensor(logits).double() / temperature
    probs = torch.softmax(scaled, dim=-1)
    return _restrict_top_p(_restrict_top_k(probs, top_k), top_p).float()


def _gumbel_argmax(probs, generator):
    uniform = torch.rand(probs.shape, generator=generator, dtype=torch.float64).clamp(1e-12, 1 - 1e-12)
    noise = -torch.log(-torch.log(uniform)).to(probs.device)
    return int(torch.argmax(torch.log(probs.double()) + noise))


def _pick_greedy(logits, settings):
    best = int(torch.nonzero(logits == logits.max())[0, 0])
    return best, float(torch.softmax(logits.double(), -1)[best])


def _pick_sample(logits, settings):
    probs = filtered_probs(logits, settings["temperature"], settings["top_k"], settings["top_p"])
    token = _gumbel_argmax(probs, settings["generator"])
    return token, float(probs[token])


_PICKERS = {"greedy": _pick_greedy, "sample": _pick_sample}


@torch.no_grad()
def generate(model, prefix_ids, max_new_tokens, *, strategy="greedy", eos_id=None,
             temperature=1.0, top_k=None, top_p=1.0, generator=None):
    pick = _PICKERS.get(strategy) or _raise(f"unknown strategy {strategy!r}")
    settings = {"temperature": temperature, "top_k": top_k, "top_p": top_p, "generator": generator}
    prefix = list(map(int, prefix_ids))

    def advance(ids, probs):
        token, prob = pick(next_token_logits(model, ids), settings)
        return ids + [token], probs + [prob], token == eos_id

    def frozen(ids, probs):
        return ids, probs, True

    transitions = {True: frozen, False: advance}
    states = itertools.accumulate(range(max_new_tokens),
                                  lambda state, _: transitions[state[2]](state[0], state[1]),
                                  initial=(prefix, [], False))
    ids, probs, stopped = _last(states)
    return ids[len(prefix):], {"token_probs": probs, "stop_reason": {True: "eos", False: "max_new_tokens"}[stopped]}


def _gnmt_score(raw, length, alpha):
    return raw / (((5 + length) / 6) ** alpha)


@torch.no_grad()
def beam_search(model, prefix_ids, max_new_tokens, beam_width=4, length_penalty=0.0, eos_id=None):
    prefix = list(map(int, prefix_ids))
    device = _device_of(model)

    def expand(state):
        live, cumulative, finished = state
        batch = torch.tensor([prefix + ids for ids in live], dtype=torch.long, device=device)
        logp = torch.log_softmax(model(batch)[:, -1].double(), dim=-1)
        totals = (cumulative.to(logp.device).unsqueeze(1) + logp).flatten()
        ranked, order = torch.sort(totals, descending=True, stable=True)
        vocab = logp.shape[1]
        children = [(live[b] + [t], s) for b, t, s in zip((order[:beam_width] // vocab).tolist(),
                                                           (order[:beam_width] % vocab).tolist(),
                                                           ranked[:beam_width].tolist())]
        ended = [c for c in children if c[0][-1] == eos_id]
        alive = [c for c in children if c[0][-1] != eos_id]
        return ([c[0] for c in alive], torch.tensor([c[1] for c in alive], dtype=torch.float64),
                finished + ended)

    transitions = {True: expand, False: lambda state: state}
    states = itertools.accumulate(range(max_new_tokens), lambda state, _: transitions[bool(state[0])](state),
                                  initial=([[]], torch.zeros(1, dtype=torch.float64), []))
    live, cumulative, finished = _last(states)
    pool = [(ids, raw, True) for ids, raw in finished] + [
        (ids, raw, False) for ids, raw in zip(live, cumulative.tolist())]
    records = [{"ids": ids, "raw_logprob": raw, "score": _gnmt_score(raw, len(ids), length_penalty),
                "finished": done} for ids, raw, done in pool]
    records.sort(key=lambda r: r["score"], reverse=True)
    return records[0]["ids"], records


def _append_along_time(past, new):
    kept = past.shape[2]
    buffer = past.new_empty(past.shape[:2] + (kept + new.shape[2],) + past.shape[3:])
    buffer[:, :, :kept] = past
    buffer[:, :, kept:] = new
    return buffer


_EXTENSIONS = {True: lambda past, new: new, False: _append_along_time}


def _extend(past, new):
    return _EXTENSIONS[past is None](past, new)


def _attend(layer, hidden, past, offset):
    attn = layer.self_attn
    batch, steps, width = hidden.shape
    heads = attn.num_heads
    head_dim = width // heads
    qkv = F.linear(hidden, attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = (t.reshape(batch, steps, heads, head_dim).transpose(1, 2) for t in qkv.chunk(3, dim=-1))
    keys = _extend(past[0], k)
    values = _extend(past[1], v)
    span = keys.shape[2]
    scores = torch.einsum("bhtd,bhsd->bhts", q, keys) / math.sqrt(head_dim)
    blocked = torch.arange(span, device=hidden.device).unsqueeze(0) > (
        torch.arange(steps, device=hidden.device).unsqueeze(1) + offset)
    probs = scores.masked_fill(blocked, float("-inf")).softmax(dim=-1)
    mixed = torch.einsum("bhts,bhsd->bhtd", probs, values)
    return attn.out_proj(mixed.transpose(1, 2).reshape(batch, steps, width)), (keys, values)


def _feed_forward(layer, hidden):
    return layer.linear2(layer.activation(layer.linear1(hidden)))


def _post_norm_block(layer, hidden, past, offset):
    attended, cache = _attend(layer, hidden, past, offset)
    hidden = layer.norm1(hidden + attended)
    return layer.norm2(hidden + _feed_forward(layer, hidden)), cache


def _pre_norm_block(layer, hidden, past, offset):
    attended, cache = _attend(layer, layer.norm1(hidden), past, offset)
    hidden = hidden + attended
    return hidden + _feed_forward(layer, layer.norm2(hidden)), cache


_BLOCKS = {False: _post_norm_block, True: _pre_norm_block}


class CachedA3LM(nn.Module):
    def __init__(self, trained_builtin_model):
        super().__init__()
        source = trained_builtin_model
        self.tok_emb = source.tok_emb
        self.register_buffer("pos_emb", source.pos_emb, persistent=False)
        self.layers = nn.ModuleList(list(source.encoder.layers))
        self.ln_f = source.ln_f
        self.head = source.head
        self.capacity = source.pos_emb.shape[0]

    def forward(self, input_ids, past_key_values=None):
        steps = input_ids.shape[1]
        offset = sum(kv[0].shape[2] for kv in (past_key_values or ())[:1])
        _require(offset + steps <= self.capacity, "context capacity exceeded by cached length plus new tokens")
        hidden = self.tok_emb(input_ids) + self.pos_emb[offset:offset + steps].unsqueeze(0)
        pasts = past_key_values or [(None, None)] * len(self.layers)

        def run(acc, pair):
            layer, past = pair
            out, cache = _BLOCKS[layer.norm_first](layer, acc[0], past, offset)
            return out, acc[1] + [cache]

        hidden, caches = functools.reduce(run, zip(self.layers, pasts), (hidden, []))
        return self.head(self.ln_f(hidden)), caches

    @staticmethod
    def cache_nbytes(past_key_values):
        return int(sum(t.numel() * t.element_size() for pair in past_key_values for t in pair))


class BigramDraft:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.counts = {}
        self.row_totals = {}

    def fit(self, training_token_ids):
        ids = list(map(int, training_token_ids))
        pairs = sorted(Counter(zip(ids, ids[1:])).items())
        grouped = itertools.groupby(pairs, key=lambda item: item[0][0])
        self.counts = {prev: {nxt: n for (_, nxt), n in group} for prev, group in grouped}
        self.row_totals = {prev: sum(row.values()) for prev, row in self.counts.items()}
        return self

    def next_probs(self, prefix_ids):
        row = self.counts.get(int(list(prefix_ids)[-1]), {})
        probs = torch.ones(self.vocab_size, dtype=torch.float32)
        probs.index_add_(0, torch.tensor(list(row.keys()), dtype=torch.long),
                         torch.tensor(list(row.values()), dtype=torch.float32))
        return probs / (sum(row.values()) + self.vocab_size)


def _inverse_cdf(probs, generator):
    cdf = torch.cumsum(probs.double().cpu(), dim=0)
    point = torch.rand((), generator=generator, dtype=torch.float64) * cdf[-1]
    return int(torch.searchsorted(cdf, point, right=True).clamp(max=cdf.numel() - 1))


@torch.no_grad()
def speculative_sample(target, draft, prefix_ids, max_new_tokens, gamma=4, eos_id=None, generator=None):
    prefix = list(map(int, prefix_ids))
    device = _device_of(target)

    def propose(context, width):
        def draw(acc, _):
            tokens, rows = acc
            q = draft.next_probs(context + tokens).double().cpu()
            return tokens + [_inverse_cdf(q, generator)], rows + [q]

        return functools.reduce(draw, range(width), ([], []))

    def block(state):
        emitted, proposed, accepted, calls, blocks, _ = state
        width = min(gamma, max_new_tokens - len(emitted))
        context = prefix + emitted
        tokens, q_rows = propose(context, width)
        batch = torch.tensor([context + tokens], dtype=torch.long, device=device)
        p_rows = torch.softmax(target(batch)[0, len(context) - 1:].double().cpu(), dim=-1)
        q = torch.stack(q_rows)
        chosen = torch.tensor(tokens).unsqueeze(1)
        p_at = p_rows[:width].gather(1, chosen).squeeze(1)
        q_at = q.gather(1, chosen).squeeze(1)
        uniforms = torch.rand(width, generator=generator, dtype=torch.float64)
        passed = int(torch.cumprod((uniforms * q_at < p_at).long(), dim=0).sum())
        residual = torch.clamp(p_rows[:width] - q, min=0)
        pool = torch.cat([residual, p_rows[width:]])
        usable = pool.sum(dim=-1, keepdim=True) > 1e-12
        correction = _inverse_cdf(torch.where(usable, pool, p_rows)[passed], generator)
        fresh = tokens[:passed] + [correction]
        cut = min([i + 1 for i, t in enumerate(fresh) if t == eos_id] + [len(fresh)])
        fresh = fresh[:cut][:max_new_tokens - len(emitted)]
        stopped = any(t == eos_id for t in fresh)
        return emitted + fresh, proposed + width, accepted + passed, calls + 1, blocks + 1, stopped

    def step(state, _):
        full = len(state[0]) >= max_new_tokens
        return {True: lambda s: s, False: block}[state[5] or full](state)

    states = itertools.accumulate(range(max_new_tokens), step, initial=([], 0, 0, 0, 0, False))
    emitted, proposed, accepted, calls, blocks, _ = _last(states)
    return emitted, {"proposed": proposed, "accepted": accepted, "target_calls": calls, "blocks": blocks}
