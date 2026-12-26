"""Tokenizers built from GGUF metadata: byte-level BPE, and SentencePiece as used by Gemma and Llama 2."""
import heapq
import re

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

_TAIL = r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_HEAD = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|"


def _split(rx):
    return pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(rx), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])


PRE = {
    "qwen2": lambda: _split(_HEAD + r"\p{N}" + _TAIL),
    "llama-bpe": lambda: _split(_HEAD + r"\p{N}{1,3}" + _TAIL),
    "smollm": lambda: pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)]),
    "gpt-2": lambda: pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
}


class BpeTok:
    def __init__(self, meta):
        kind, pre = meta.get("tokenizer.ggml.model"), meta.get("tokenizer.ggml.pre", "gpt-2")
        if kind != "gpt2" or pre not in PRE:
            raise ValueError(f"Tokenizer '{kind}/{pre}' is not supported yet. Supported: llama, {', '.join(PRE)}.")
        toks = meta["tokenizer.ggml.tokens"]
        types = meta.get("tokenizer.ggml.token_type", [1] * len(toks))
        merges = [tuple(m.split(" ", 1)) for m in meta["tokenizer.ggml.merges"]]
        self.merges = meta["tokenizer.ggml.merges"]
        self.t = Tokenizer(models.BPE({t: i for i, t in enumerate(toks)}, merges))
        if pre == "qwen2":
            self.t.normalizer = normalizers.NFC()
        self.t.pre_tokenizer = PRE[pre]()
        self.t.decoder = decoders.ByteLevel()
        self.t.add_special_tokens([AddedToken(t, special=True, normalized=False)
                                   for t, k in zip(toks, types) if k == 3])
        self.t.add_tokens([AddedToken(t, normalized=False) for t, k in zip(toks, types) if k == 4])
        self.control = {i for i, k in enumerate(types) if k == 3}
        self.bos = meta.get("tokenizer.ggml.bos_token_id") if meta.get("tokenizer.ggml.add_bos_token") else None
        self.eos = {meta.get("tokenizer.ggml.eos_token_id")} | {
            i for i in self.control if toks[i] in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>")}
        self.n = len(toks)
        self.raw = toks

    def encode(self, text):
        ids = self.t.encode(text, add_special_tokens=False).ids
        return ([self.bos] if self.bos is not None else []) + ids

    def piece(self, i):
        if i >= self.n:
            return f"[{i}]"
        return self.raw[i] if i in self.control else self.t.decode([i], skip_special_tokens=False)

    def text(self, ids):
        return self.t.decode(ids, skip_special_tokens=False)


class SpmTok:
    """Repeatedly joins the neighbouring pair whose joined piece has the best score."""

    def __init__(self, meta):
        self.raw = toks = meta["tokenizer.ggml.tokens"]
        self.score, types = meta["tokenizer.ggml.scores"], meta["tokenizer.ggml.token_type"]
        self.n = len(toks)
        self.types = types
        self.id = {}
        for i, t in enumerate(toks):
            self.id.setdefault(t, i)
        self.control = {i for i, k in enumerate(types) if k == 3}
        self.byte = {int(toks[i][3:5], 16): i for i, k in enumerate(types) if k == 6}
        self.unbyte = {i: b for b, i in self.byte.items()}
        whole = sorted((toks[i] for i, k in enumerate(types) if k in (3, 4)), key=len, reverse=True)
        self.split = re.compile("(" + "|".join(map(re.escape, whole)) + ")") if whole else None
        self.bos = meta.get("tokenizer.ggml.bos_token_id") if meta.get("tokenizer.ggml.add_bos_token", True) else None
        self.prefix = meta.get("tokenizer.ggml.add_space_prefix", True)
        self.eos = {meta.get("tokenizer.ggml.eos_token_id")} | {self.id[t] for t in ("<end_of_turn>", "<eos>") if t in self.id}

    def _join(self, text):
        s = list(text)
        nxt, prv = list(range(1, len(s) + 1)), list(range(-1, len(s) - 1))
        q = []

        def offer(a):
            b = nxt[a]
            if b < len(s):
                i = self.id.get(s[a] + s[b])
                if i is not None:
                    heapq.heappush(q, (-self.score[i], a, b, s[a] + s[b]))
        for a in range(len(s)):
            offer(a)
        while q:
            _, a, b, t = heapq.heappop(q)
            if not s[a] or nxt[a] != b or s[a] + s[b] != t:
                continue
            s[a], s[b], nxt[a] = t, "", nxt[b]
            if nxt[b] < len(s):
                prv[nxt[b]] = a
            offer(a)
            if prv[a] >= 0:
                offer(prv[a])
        out = []
        for t in filter(None, s):
            i = self.id.get(t)
            out += [i] if i is not None else [self.byte[c] for c in t.encode()]
        return out

    def encode(self, text):
        ids, after_special = [], True
        for n, part in enumerate(self.split.split(text) if self.split else [text]):
            if not part:
                continue
            if n % 2:
                ids.append(self.id[part])
                after_special = True
            else:
                if self.prefix and after_special:
                    part = " " + part
                ids += self._join(part.replace(" ", "\u2581"))
                after_special = False
        return ([self.bos] if self.bos is not None else []) + ids

    def piece(self, i):
        if i in self.unbyte:
            b = self.unbyte[i]
            return chr(b) if b < 128 else f"<{b:02X}>"
        return self.raw[i].replace("\u2581", " ") if i < self.n else f"[{i}]"

    def text(self, ids):
        out = b""
        for i in ids:
            out += bytes([self.unbyte[i]]) if i in self.unbyte else self.piece(i).encode()
        return out.decode("utf-8", "replace")


class Gemma4Tok(SpmTok):
    """Gemma 4: byte-pair merges on whole lines, with the same specials and byte pieces as SentencePiece."""

    def __init__(self, meta):
        super().__init__(meta)
        self.merges = meta["tokenizer.ggml.merges"]
        merges = [tuple(m.split(" ", 1)) for m in self.merges]
        self.bpe = Tokenizer(models.BPE(self.id, merges, byte_fallback=True))
        self.bpe.pre_tokenizer = pre_tokenizers.Split(Regex(r"[^\n]+|\n+"), "isolated")
        self.bos, self.prefix = meta["tokenizer.ggml.bos_token_id"], False
        self.eos |= {self.id[t] for t in ("<turn|>", "<|tool_response>") if t in self.id}

    def _join(self, text):
        return self.bpe.encode(text, add_special_tokens=False).ids


def Tok(meta):
    if meta.get("tokenizer.ggml.model") == "gemma4":
        return Gemma4Tok(meta)
    if meta.get("tokenizer.ggml.model") == "llama" and "tokenizer.ggml.scores" in meta:
        return SpmTok(meta)
    return BpeTok(meta)
