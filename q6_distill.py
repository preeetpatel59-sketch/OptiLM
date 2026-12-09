import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import common
from q2_classifier import SentimentClassifier, make_classifier


def distillation_loss(student_logits, teacher_logits, labels, tau=2.0, kd_weight=0.5):
    student = student_logits.float()
    teacher = teacher_logits.detach().float()
    log_hard = torch.log_softmax(student, dim=-1)
    hard = -log_hard.gather(1, labels.view(-1, 1)).squeeze(1).mean()
    log_soft_student = torch.log_softmax(student / tau, dim=-1)
    log_soft_teacher = torch.log_softmax(teacher / tau, dim=-1)
    teacher_mass = log_soft_teacher.exp()
    divergence = (torch.special.xlogy(teacher_mass, teacher_mass) - teacher_mass * log_soft_student).sum(-1)
    soft = (tau ** 2) * divergence.mean()
    total = (1 - kd_weight) * hard + kd_weight * soft
    return total, {"ce": float(hard.detach()), "kd": float(soft.detach())}


def reload_q6(mode, root=None):
    saved = common.load_weights("q6", root)
    entry = saved[mode]
    config = entry["config"]
    model = make_classifier(config["student"], None, mode="full", revision=config.get("revision"))
    outcome = model.load_state_dict(entry["state"], strict=False)
    missing_trained = [k for k in outcome.missing_keys if k.startswith("classifier.")]
    assert not outcome.unexpected_keys and not missing_trained, (outcome.unexpected_keys, missing_trained)
    tokenizer = AutoTokenizer.from_pretrained(config["student"], revision=config.get("revision"))
    collate = common.make_classifier_collate(tokenizer, max_length=config["max_length"])
    return common.ClassifierPredictor(model.eval(), collate)
