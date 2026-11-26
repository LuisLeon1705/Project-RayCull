"""Corpus local (sin descargas) y construcción de pajares NIAH.

Pajar = documentos de TinyStories-V2 y de las respuestas/contextos de dolly-15k, mezclados.
Particiones disjuntas: entrenamiento = TinyStories train (primeros MB) + dolly índices pares;
evaluación = TinyStories valid + dolly índices impares.
"""
from __future__ import annotations

import glob
import json
import os
import random
from dataclasses import dataclass

from tokenizers import Tokenizer

HF = os.path.expanduser("~/.cache/huggingface/hub")
TS_DIR = glob.glob(os.path.join(HF, "datasets--roneneldan--TinyStories/snapshots/*"))[0]
DOLLY = glob.glob(os.path.join(HF, "datasets--databricks--databricks-dolly-15k/snapshots/*/databricks-dolly-15k.jsonl"))[0]

ADJ = ("amber brave calm dusty eager fuzzy gentle hollow icy jolly keen lucky misty noble olive proud quiet "
       "rapid silent tidy upper vivid witty young zesty bold crisp dim frosty grand").split()
NOUN = ("anchor badger canyon dolphin ember falcon glacier harbor island jungle kettle lantern meadow nebula "
        "orchid pebble quarry river saddle tunnel valley walrus yarrow zephyr beacon cobalt drum fjord").split()


def load_docs(split: str, max_ts_bytes: int = 40_000_000) -> list[str]:
    docs: list[str] = []
    if split == "train":
        with open(os.path.join(TS_DIR, "TinyStoriesV2-GPT4-train.txt"), encoding="utf-8") as f:
            txt = f.read(max_ts_bytes)
    else:
        with open(os.path.join(TS_DIR, "TinyStoriesV2-GPT4-valid.txt"), encoding="utf-8") as f:
            txt = f.read()
    docs += [d.strip() for d in txt.split("<|endoftext|>") if len(d.strip()) > 200]
    with open(DOLLY, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if (i % 2 == 0) != (split == "train"):
                continue
            r = json.loads(line)
            body = (r.get("context") or "") + "\n" + (r.get("response") or "")
            if len(body) > 200:
                docs.append(body.strip())
    return docs


@dataclass
class Prompt:
    ids: list[int]
    needles: list[dict]  # {key, value, value_span: (a, b)} posiciones de los dígitos [a, b)
    target: int  # índice de la aguja preguntada (-1 si no hay pregunta)
    answer: str
    tail_len: int = 0  # tokens de la pregunta al final


class Builder:
    def __init__(self, tok: Tokenizer, split: str, seed: int):
        self.tok = tok
        self.rng = random.Random(seed)
        docs = load_docs(split)
        self.rng.shuffle(docs)
        self.docs = docs
        self.doc_ids = [None] * len(docs)
        self.cursor = 0

    def _doc(self) -> list[int]:
        i = self.cursor % len(self.docs)
        self.cursor += 1
        if self.doc_ids[i] is None:
            self.doc_ids[i] = self.tok.encode(self.docs[i] + "\n\n").ids
        return self.doc_ids[i]

    def haystack(self, n: int) -> list[int]:
        out: list[int] = []
        while len(out) < n:
            out += self._doc()
        return out[:n]

    def enc(self, s: str) -> list[int]:
        return self.tok.encode(s).ids

    def niah(self, n_tokens: int, n_needles: int, ask: bool = True) -> Prompt:
        rng = self.rng
        keys = set()
        while len(keys) < n_needles:
            keys.add(f"{rng.choice(ADJ)}-{rng.choice(NOUN)}")
        needles = [{"key": k, "value": str(rng.randint(1_000_000, 9_999_999))} for k in keys]
        target = rng.randrange(n_needles) if ask else -1
        tail = []
        answer = ""
        if ask:
            k = needles[target]["key"]
            tail = self.enc(f"\n\nQuestion: What is the special magic number for {k}?\n"
                            f"Answer: The special magic number for {k} is:")
            answer = needles[target]["value"]
        pieces = []
        for nd in needles:
            pre = self.enc(f" The special magic number for {nd['key']} is:")
            val = self.enc(" " + nd["value"])
            post = self.enc(". ")
            pieces.append((pre, val, post))
        budget = n_tokens - len(tail) - sum(len(a) + len(b) + len(c) for a, b, c in pieces)
        hay = self.haystack(budget)
        depths = sorted(rng.uniform(0.05, 0.95) for _ in needles)
        ids: list[int] = []
        last = 0
        for nd, (pre, val, post), d in zip(needles, pieces, depths):
            cut = int(d * budget)
            ids += hay[last:cut]
            last = cut
            ids += pre
            a = len(ids)
            ids += val
            nd["value_span"] = (a, len(ids))
            ids += post
        ids += hay[last:]
        ids += tail
        return Prompt(ids=ids, needles=needles, target=target, answer=answer, tail_len=len(tail))
