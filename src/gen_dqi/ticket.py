"""DQI re-roll tickets (own code; scheme of team ThemBones' midprize_nb_reroll.py, Apache-2.0).

A ticket = file A + one trailing INFO_TAG op whose text is 'reroll:<label>'. No gate changes: the verifier's draw is
sha256(canonical kmb) + salt, so the tag only re-rolls the random draw. Implemented on gen_dqi.kmb arrays, so the
ticket of any of our own outputs is one function call (append), and the file A of a published ticket is strip.
"""
from __future__ import annotations

import numpy as np

from . import kmb as K

PREFIX = 'reroll:'


def append(k: K.Kmb, label: str) -> K.Kmb:
    tag = (PREFIX + label).encode('utf-8')
    last = int(k.tag_ends[-1]) if len(k.tag_ends) else 0
    return K.Kmb(k.num_qubits, k.num_bits, k.registers_raw, k.num_registers,
                 np.concatenate([k.ops, np.array([K.INFO_TAG], np.uint8)]), k.s, k.angles_raw,
                 np.concatenate([k.tag_ends, np.array([last + len(tag)], np.uint64)]), k.tag_chars + tag,
                 meta=dict(k.meta, reroll=label))


def strip(k: K.Kmb):
    """Return (label, file A). Refuses unless the last op is an INFO_TAG with a 'reroll:' text."""
    if int(k.ops[-1]) != K.INFO_TAG:
        raise ValueError('last op is not an INFO_TAG')
    start = int(k.tag_ends[-2]) if len(k.tag_ends) > 1 else 0
    text = k.tag_chars[start:].decode('utf-8')
    if not text.startswith(PREFIX):
        raise ValueError(f'last tag is not a re-roll tag: {text!r}')
    return text[len(PREFIX):], K.Kmb(k.num_qubits, k.num_bits, k.registers_raw, k.num_registers, k.ops[:-1], k.s,
                                     k.angles_raw, k.tag_ends[:-1], k.tag_chars[:start], meta=dict(k.meta))
