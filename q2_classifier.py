import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import common


def _require(condition, message):
    return condition or (_ for _ in ()).throw(ValueError(message))


def last_nonpad(hidden_states, attention_mask):
    mask = attention_mask.long()
    _require(bool((mask.sum(dim=-1) > 0).all()), "every row needs at least one attended position")
    ranks = mask * torch.arange(1, mask.shape[1] + 1, device=mask.device)
    final = ranks.argmax(dim=-1)
    index = final.view(-1, 1, 1).expand(-1, 1, hidden_states.shape[-1])
    return torch.gather(hidden_states, 1, index).squeeze(1)


def _default_mask(input_ids, inputs_embeds):
    reference = next(t for t in (input_ids, inputs_embeds) if t is not None)
    return torch.ones(reference.shape[:2], dtype=torch.long, device=reference.device)


class SentimentClassifier(nn.Module):
    def __init__(self, backbone, hidden_size, num_classes=2):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.backbone_eval = False

    def train(self, mode=True):
        super().train(mode)
        return self._pin_backbone()

    def _pin_backbone(self):
        {True: self.backbone.eval, False: lambda: None}[self.backbone_eval]()
        return self

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        mask = next(m for m in (attention_mask, _default_mask(input_ids, inputs_embeds)) if m is not None)
        hidden = self.backbone(input_ids=input_ids, attention_mask=mask,
                               inputs_embeds=inputs_embeds).last_hidden_state
        return self.classifier(last_nonpad(hidden, mask))


def classification_loss(model, batch):
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    return F.cross_entropy(logits.float(), batch["labels"])


_FROZEN_BY_MODE = {"full": False, "linear_probe": True, "frozen": True}


def make_classifier(backbone_id=common.BACKBONE_ID, initial_head_state=None, mode="full", revision=None):
    frozen = _FROZEN_BY_MODE[mode]
    backbone = AutoModel.from_pretrained(backbone_id, revision=revision)
    model = SentimentClassifier(backbone, backbone.config.hidden_size)
    {True: model.classifier.load_state_dict, False: lambda state: None}[initial_head_state is not None](
        initial_head_state)
    list(map(lambda p: p.requires_grad_(not frozen), backbone.parameters()))
    model.backbone_eval = frozen
    return model.to(common.DEVICE).train()


def reload_q2(method, root=None):
    saved = common.load_weights("q2", root)
    entry = saved[method]
    config = entry["config"]
    model = make_classifier(config["backbone"], saved["initial_head"], mode=method, revision=config.get("revision"))
    outcome = model.load_state_dict(entry["state"], strict=False)
    _require(not outcome.unexpected_keys, f"unexpected keys in saved state: {outcome.unexpected_keys[:3]}")
    tokenizer = AutoTokenizer.from_pretrained(config["backbone"], revision=config.get("revision"))
    collate = common.make_classifier_collate(tokenizer, max_length=config["max_length"])
    return common.ClassifierPredictor(model.eval(), collate)
