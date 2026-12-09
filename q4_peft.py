import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.pytorch_utils import Conv1D

import common
from q2_classifier import SentimentClassifier, last_nonpad, make_classifier


def _raise(message):
    raise ValueError(message)


def _require(condition, message):
    return condition or _raise(message)


_BLOCK_INDEX = {"q": 0, "k": 1, "v": 2}


def _ordered(targets):
    return tuple(sorted(targets, key=_BLOCK_INDEX.__getitem__))


def _uniform_bound(shape, bound, generator, dtype):
    return (torch.rand(shape, generator=generator, dtype=dtype) * 2 - 1) * bound


class SoftPrompt(nn.Module):
    def __init__(self, init_embeddings):
        super().__init__()
        self.prompt = nn.Parameter(init_embeddings.detach().clone().float())

    def forward(self, token_embeddings, attention_mask):
        batch = token_embeddings.shape[0]
        prefix = self.prompt.unsqueeze(0).expand(batch, -1, -1).to(token_embeddings.dtype)
        lead = torch.ones(batch, self.prompt.shape[0], dtype=attention_mask.dtype, device=attention_mask.device)
        return torch.cat([prefix, token_embeddings], dim=1), torch.cat([lead, attention_mask], dim=1)


class SoftPromptClassifier(nn.Module):
    def __init__(self, clf, soft_prompt):
        super().__init__()
        self.clf, self.soft = clf, soft_prompt

    def forward(self, input_ids=None, attention_mask=None):
        mask = next(m for m in (attention_mask, torch.ones_like(input_ids)) if m is not None)
        embeddings = self.clf.backbone.get_input_embeddings()(input_ids)
        joined, extended = self.soft(embeddings, mask)
        hidden = self.clf.backbone(inputs_embeds=joined, attention_mask=extended).last_hidden_state
        text_hidden = hidden[:, self.soft.prompt.shape[0]:]
        return self.clf.classifier(last_nonpad(text_hidden, mask))


class BottleneckAdapter(nn.Module):
    def __init__(self, hidden_size, bottleneck=16, init_std=None):
        super().__init__()
        self.down = nn.Linear(hidden_size, bottleneck)
        self.up = nn.Linear(bottleneck, hidden_size)
        self.enabled = True
        gaussian = lambda module: (nn.init.normal_(module.weight, std=init_std), nn.init.zeros_(module.bias))
        zeroed = lambda module: (nn.init.zeros_(module.weight), nn.init.zeros_(module.bias))
        {True: lambda: list(map(gaussian, (self.down, self.up))),
         False: lambda: zeroed(self.up)}[init_std is not None]()

    def forward(self, hidden_states):
        return {True: lambda: hidden_states + self.up(F.gelu(self.down(hidden_states))),
                False: lambda: hidden_states}[self.enabled]()


def _fresh_pair(rank, d_in, d_out, swap_ab):
    A = torch.empty(rank, d_in)
    B = torch.empty(d_out, rank)
    standard = lambda: (nn.init.kaiming_uniform_(A, a=math.sqrt(5)), nn.init.zeros_(B))
    swapped = lambda: (nn.init.zeros_(A), nn.init.kaiming_uniform_(B, a=math.sqrt(5)))
    {True: swapped, False: standard}[swap_ab]()
    return nn.Parameter(A), nn.Parameter(B)


class LoRAConv1D(nn.Module):
    def __init__(self, base_conv1d, rank=8, alpha=16, targets=None, swap_ab=False):
        super().__init__()
        self.base = base_conv1d
        list(map(lambda p: p.requires_grad_(False), self.base.parameters()))
        d_in, d_out = self.base.weight.shape
        self.scaling = alpha / rank
        self.targets = None if targets is None else _ordered(targets)
        self.width = d_out // 3
        {True: self._build_whole, False: self._build_blocks}[self.targets is None](rank, d_in, d_out, swap_ab)

    def _build_whole(self, rank, d_in, d_out, swap_ab):
        self.lora_A, self.lora_B = _fresh_pair(rank, d_in, d_out, swap_ab)
        return None

    def _build_blocks(self, rank, d_in, d_out, swap_ab):
        made = {t: _fresh_pair(rank, d_in, self.width, swap_ab) for t in self.targets}
        self.block_A = nn.ParameterDict({t: pair[0] for t, pair in made.items()})
        self.block_B = nn.ParameterDict({t: pair[1] for t, pair in made.items()})
        return None

    def _update_blocks(self, make_block):
        zero = make_block(None)
        pieces = [{True: make_block, False: lambda _t: zero}[t in (self.targets or ())](t)
                  for t in sorted(_BLOCK_INDEX, key=_BLOCK_INDEX.get)]
        return torch.cat(pieces, dim=-1)

    def forward(self, x):
        whole = lambda: self.scaling * F.linear(F.linear(x, self.lora_A), self.lora_B)
        piece = lambda t: self.scaling * F.linear(F.linear(x, self.block_A[t]), self.block_B[t])
        zero_piece = lambda t: x.new_zeros(*x.shape[:-1], self.width)
        blocks = lambda: self._update_blocks(lambda t: {True: zero_piece, False: piece}[t is None](t))
        return self.base(x) + {True: whole, False: blocks}[self.targets is None]()

    def merged_copy(self):
        d_in, d_out = self.base.weight.shape
        merged = Conv1D(d_out, d_in).to(self.base.weight.device, self.base.weight.dtype)
        whole = lambda: self.scaling * (self.lora_B @ self.lora_A).T
        piece = lambda t: self.scaling * (self.block_B[t] @ self.block_A[t]).T
        zero_piece = lambda t: self.base.weight.new_zeros(d_in, self.width)
        blocks = lambda: self._update_blocks(lambda t: {True: zero_piece, False: piece}[t is None](t))
        update = {True: whole, False: blocks}[self.targets is None]().detach()
        merged.weight = nn.Parameter(self.base.weight.detach().clone() + update)
        merged.bias = nn.Parameter(self.base.bias.detach().clone())
        return merged


LORMA_VARIANT = {
    "name": "LoRMA_plus",
    "equation": "W' = (I + (alpha/r) B A) W0, with B in R^{d_out x r}, A in R^{r x d_out}",
    "paper_version": "Bihany et al., arXiv:2506.07621 (LoRMA, additive rank-inflation variant)",
}


def make_lorma_factors(d_in, d_out, rank, init=False, generator=None, dtype=torch.float64, swap_ab=False):
    shape_a, shape_b = (rank, d_out), (d_out, rank)
    noise = lambda shape: 0.2 * torch.randn(shape, generator=generator, dtype=dtype)
    spread = lambda shape, fan_in: _uniform_bound(shape, 1 / math.sqrt(fan_in), generator, dtype)
    zeros = lambda shape: torch.zeros(shape, dtype=dtype)
    paper = lambda: (spread(shape_a, d_out), zeros(shape_b))
    swapped = lambda: (zeros(shape_a), spread(shape_b, rank))
    random_pair = lambda: (noise(shape_a), noise(shape_b))
    return {(True, False): paper, (True, True): swapped, (False, False): random_pair,
            (False, True): random_pair}[(bool(init), bool(swap_ab))]()


def _scale_of(variant_config):
    return float((variant_config or {}).get("scale", 1.0))


def lorma_dense(x, frozen_weight, factors, variant_config=None):
    A, B = factors
    identity = torch.eye(frozen_weight.shape[0], dtype=frozen_weight.dtype, device=frozen_weight.device)
    adapted = (identity + _scale_of(variant_config) * (B @ A)) @ frozen_weight
    return x @ adapted.T


def lorma_reordered(x, frozen_weight, factors, variant_config=None):
    A, B = factors
    base = x @ frozen_weight.T
    return base + _scale_of(variant_config) * ((base @ A.T) @ B.T)


class LoRMAConv1D(nn.Module):
    def __init__(self, base_conv1d, rank=8, variant_config=None, targets=None, swap_ab=False):
        super().__init__()
        self.base = base_conv1d
        list(map(lambda p: p.requires_grad_(False), self.base.parameters()))
        d_in, d_out = self.base.weight.shape
        self.variant_config = dict(variant_config or {})
        self.targets = None if targets is None else _ordered(targets)
        self.width = d_out // 3
        generator = torch.Generator().manual_seed(common.SEED)
        dtype = self.base.weight.dtype
        keys = {True: (None,), False: self.targets}[self.targets is None]
        sizes = {None: d_out, "q": self.width, "k": self.width, "v": self.width}
        made = {t: make_lorma_factors(d_in, sizes[t], rank, init=True, generator=generator, dtype=dtype,
                                      swap_ab=swap_ab) for t in keys}
        self.factor_A = nn.ParameterDict({str(t): nn.Parameter(f[0]) for t, f in made.items()})
        self.factor_B = nn.ParameterDict({str(t): nn.Parameter(f[1]) for t, f in made.items()})

    def _transform(self, key, y0):
        return lorma_reordered_on_output(y0, (self.factor_A[key], self.factor_B[key]), self.variant_config)

    def forward(self, x):
        y0 = torch.matmul(x, self.base.weight)
        whole = lambda: self._transform("None", y0)
        chunks = y0.split(self.width, dim=-1)
        pick = lambda i, t: {True: lambda: self._transform(t, chunks[i]), False: lambda: chunks[i]}[
            t in (self.targets or ())]()
        blocks = lambda: torch.cat([pick(i, t) for t, i in sorted(_BLOCK_INDEX.items(), key=lambda kv: kv[1])], dim=-1)
        return {True: whole, False: blocks}[self.targets is None]() + self.base.bias


def lorma_reordered_on_output(y0, factors, variant_config=None):
    A, B = factors
    return y0 + _scale_of(variant_config) * ((y0 @ A.T) @ B.T)


def _apply_to_first(output, transform):
    return {True: lambda: (transform(output[0]),) + tuple(output[1:]), False: lambda: transform(output)}[
        isinstance(output, tuple)]()


def _blocks_of(clf):
    return list(clf.backbone.h)


_DEFAULT_PROMPT_LENGTH = 16


def _default_token_ids(count):
    ranking = torch.randperm(5000, generator=torch.Generator().manual_seed(common.SEED))
    return ranking[:count].tolist()


def _label_token_ids(count, backbone_id):
    tokenizer = AutoTokenizer.from_pretrained(backbone_id)
    firsts = [tokenizer.encode(word)[0] for word in (" negative", " positive")]
    return list(itertools.islice(itertools.cycle(firsts), count))


def _prompt_embeddings(clf, config):
    count = int(config.get("num_virtual_tokens", _DEFAULT_PROMPT_LENGTH))
    table = clf.backbone.get_input_embeddings().weight.detach()
    from_ids = lambda ids: table[torch.as_tensor(ids, dtype=torch.long, device=table.device)].clone()
    generator = torch.Generator().manual_seed(common.SEED)
    drawn = lambda: (torch.rand(count, table.shape[1], generator=generator) - 0.5).to(table.device)
    builders = {
        "vocab": lambda: from_ids(config.get("init_token_ids") or _default_token_ids(count)),
        "random": drawn,
        "class_label": lambda: from_ids(config.get("init_token_ids") or _label_token_ids(
            count, config.get("backbone", common.BACKBONE_ID))),
    }
    return builders[config.get("init", "vocab")]()


def _attach_soft_prompt(clf, config):
    return SoftPromptClassifier(clf, SoftPrompt(_prompt_embeddings(clf, config)))


def _attach_adapter(clf, config):
    width = clf.backbone.config.hidden_size
    blocks = _blocks_of(clf)
    clf.adapters = nn.ModuleList([BottleneckAdapter(width, config.get("bottleneck", 16),
                                                    config.get("adapter_init_std")) for _ in blocks])
    list(map(lambda pair: pair[0].register_forward_hook(
        lambda module, inputs, output, adapter=pair[1]: _apply_to_first(output, adapter)), zip(blocks, clf.adapters)))
    return clf


def _attach_lora(clf, config):
    targets = config.get("targets")
    rank, alpha = int(config.get("rank", 8)), config.get("alpha", 2 * int(config.get("rank", 8)))
    swap = bool(config.get("swap_ab", False))
    qkv = None if targets is None else tuple(t for t in targets if t in _BLOCK_INDEX)
    wants_fused = targets is None or len(qkv) > 0
    wants_output = targets is not None and "o" in targets

    def wrap(block):
        {True: lambda: setattr(block.attn, "c_attn", LoRAConv1D(block.attn.c_attn, rank, alpha, qkv, swap)),
         False: lambda: None}[wants_fused]()
        {True: lambda: setattr(block.attn, "c_proj", LoRAConv1D(block.attn.c_proj, rank, alpha, None, swap)),
         False: lambda: None}[wants_output]()

    list(map(wrap, _blocks_of(clf)))
    return clf


def _attach_lorma(clf, config):
    targets = config.get("targets")
    rank, alpha = int(config.get("rank", 8)), config.get("alpha", 2 * int(config.get("rank", 8)))
    variant = {**LORMA_VARIANT, "scale": alpha / rank}
    swap = bool(config.get("swap_ab", False))
    qkv = None if targets is None else tuple(t for t in targets if t in _BLOCK_INDEX)
    wants_output = targets is not None and "o" in targets
    wants_fused = targets is None or len(qkv) > 0

    def wrap(block):
        {True: lambda: setattr(block.attn, "c_attn", LoRMAConv1D(block.attn.c_attn, rank, variant, qkv, swap)),
         False: lambda: None}[wants_fused]()
        {True: lambda: setattr(block.attn, "c_proj", LoRMAConv1D(block.attn.c_proj, rank, variant, None, swap)),
         False: lambda: None}[wants_output]()

    list(map(wrap, _blocks_of(clf)))
    return clf


_ATTACHERS = {"soft_prompt": _attach_soft_prompt, "adapter": _attach_adapter,
              "lora": _attach_lora, "lorma": _attach_lorma}


def attach_peft(classifier, method, config=None):
    config = dict(config or {})
    attach = _ATTACHERS.get(method) or _raise(f"unknown PEFT method {method!r}")
    list(map(lambda p: p.requires_grad_(False), classifier.parameters()))
    model = attach(classifier, config)
    classifier.classifier.requires_grad_(True)
    model = model.to(common.DEVICE)
    return model, [name for name, p in model.named_parameters() if p.requires_grad]


def reload_q4(method, root=None):
    saved = common.load_weights("q4", root)
    entry = saved[method]
    config = entry["config"]
    clf = make_classifier(config["backbone"], None, mode="frozen", revision=config.get("revision"))
    model, _ = attach_peft(clf, method, config)
    outcome = model.load_state_dict(entry["state"], strict=False)
    _require(not outcome.unexpected_keys, f"unexpected keys in saved state: {outcome.unexpected_keys[:3]}")
    tokenizer = AutoTokenizer.from_pretrained(config["backbone"], revision=config.get("revision"))
    collate = common.make_classifier_collate(tokenizer, max_length=config["max_length"])
    return common.ClassifierPredictor(model.eval(), collate)
