from collections import Counter

import common

LABELS = common.LABELS

_EMPTY_PREDICTION = {"imdb": -1}
_IS_VALID = {"imdb": lambda a: a in (0, 1)}


def _read_line(line, names):
    head, separator, tail = line.partition(":")
    body = tail.strip().casefold().removesuffix(".")
    return bool(separator) and head.strip().casefold() == "label", names.get(body, -1)


def parse_label(generated_text, label_names=LABELS):
    names = {name.casefold(): index for index, name in enumerate(label_names)}
    lines = [line.strip() for line in str(generated_text).splitlines() if line.strip()]
    parsed = [_read_line(line, names) for line in lines]
    final_is_label, final_value = (parsed or [(False, -1)])[-1]
    stated = {value for is_label, value in parsed if is_label}
    return final_value if {True: stated == {final_value}, False: False}[final_is_label] else -1


def self_consistency(answers, task):
    usable = _IS_VALID[task]
    valid = [a for a in answers if usable(a)]
    tally = Counter(valid)
    top = max(tally.values(), default=0)
    winners = sorted(value for value, count in tally.items() if count == top and top > 0)
    prediction = (winners or [_EMPTY_PREDICTION[task]])[0]
    return prediction, len(valid), len(winners) > 1
