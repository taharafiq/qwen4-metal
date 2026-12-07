#!/usr/bin/env python3
"""Standalone zero-dependency pure-Python GGUF byte-level BPE tokenizer for Qwen4-35B-A3B.

Supports Qwen2 / Qwen3.5 / Qwen4 pre-tokenizer regexes directly from GGUF metadata
with zero external libraries (Python stdlib only).
"""
from __future__ import annotations

import heapq
import re
import struct
import unicodedata
from pathlib import Path


def _build_gpt2_byte_maps() -> tuple[dict[int, str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


_BYTE_TO_UNI, _UNI_TO_BYTE = _build_gpt2_byte_maps()
_SCALAR_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _match_contraction(text: str, pos: int, n: int) -> int:
    if pos + 1 >= n or text[pos] != "'":
        return 0
    c1 = text[pos + 1].lower()
    if c1 in ("s", "t", "m", "d"):
        return 2
    if pos + 2 < n:
        c2 = text[pos + 1 : pos + 3].lower()
        if c2 in ("re", "ve", "ll"):
            return 3
    return 0


def pretokenize_qwen(text: str, include_marks: bool = True) -> list[str]:
    r"""Pure-Python exact implementation of Qwen3.5/Qwen4 (include_marks=True) & Qwen2 (False):
      (?i:'s|'t|'re|'ve|'m|'ll|'d)
      | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+   (or \p{L}+ if not include_marks)
      | \p{N}
      |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*    (or [^\s\p{L}\p{N}]+)
      | \s*[\r\n]+
      | \s+(?!\S)
      | \s+
    """
    n = len(text)
    if n == 0:
        return []

    # Pre-classify: 0=\r\n, 1=other \s, 2=\p{L}, 3=\p{M}, 4=\p{N}, 5=other
    cats = [5] * n
    for idx, ch in enumerate(text):
        if ch == "\r" or ch == "\n":
            cats[idx] = 0
        elif ch.isspace():
            cats[idx] = 1
        else:
            uc = unicodedata.category(ch)[0]
            if uc == "L":
                cats[idx] = 2
            elif uc == "M":
                cats[idx] = 3
            elif uc == "N":
                cats[idx] = 4
            else:
                cats[idx] = 5

    word_cats = (2, 3) if include_marks else (2,)
    non_punct_cats = (0, 1, 2, 3, 4) if include_marks else (0, 1, 2, 4)
    out: list[str] = []
    i = 0

    while i < n:
        # 1. Contraction
        cl = _match_contraction(text, i, n)
        if cl:
            out.append(text[i : i + cl])
            i += cl
            continue

        c0 = cats[i]

        # 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if c0 in word_cats:
            j = i + 1
            while j < n and cats[j] in word_cats:
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if c0 not in (0, 2, 4) and i + 1 < n and cats[i + 1] in word_cats:
            j = i + 2
            while j < n and cats[j] in word_cats:
                j += 1
            out.append(text[i:j])
            i = j
            continue

        # 3. \p{N} (single digit/numeric char)
        if c0 == 4:
            out.append(text[i])
            i += 1
            continue

        # 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (text[i] == " " and i + 1 < n and cats[i + 1] not in non_punct_cats) or (c0 not in non_punct_cats):
            j = i + 1 if text[i] == " " else i
            while j < n and cats[j] not in non_punct_cats:
                j += 1
            while j < n and cats[j] == 0:
                j += 1
            out.append(text[i:j])
            i = j
            continue

        # 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
        j = i
        last_nl = -1
        while j < n and cats[j] in (0, 1):
            if cats[j] == 0:
                last_nl = j
            j += 1
        if last_nl != -1:
            out.append(text[i : last_nl + 1])
            i = last_nl + 1
        elif j < n and j - i > 1:
            out.append(text[i : j - 1])
            i = j - 1
        else:
            out.append(text[i:j])
            i = j

    return out


def _read_gguf_tokenizer_kv(gguf_path: str | Path) -> tuple[list[str], list[int], list[str], str]:
    tokens: list[str] = []
    token_types: list[int] = []
    merges: list[str] = []
    pre_type = "qwen35"

    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        _ver, _nt, nkv = struct.unpack("<IQQ", f.read(20))

        def rstr_bytes() -> bytes:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln)

        def skip_val(t: int) -> None:
            if t in _SCALAR_SZ:
                f.seek(_SCALAR_SZ[t], 1)
            elif t == 8:
                ln = struct.unpack("<Q", f.read(8))[0]
                f.seek(ln, 1)
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in _SCALAR_SZ:
                    f.seek(_SCALAR_SZ[et] * cnt, 1)
                else:
                    for _ in range(cnt):
                        skip_val(et)
            else:
                raise ValueError(f"Unknown GGUF KV type {t}")

        need = 4
        for _ in range(nkv):
            key = rstr_bytes().decode("utf-8", "replace")
            vt = struct.unpack("<I", f.read(4))[0]
            if key == "tokenizer.ggml.pre" and vt == 8:
                pre_type = rstr_bytes().decode("utf-8", "replace")
                need -= 1
            elif key == "tokenizer.ggml.tokens" and vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                assert et == 8
                tokens = [rstr_bytes().decode("utf-8") for _ in range(cnt)]
                need -= 1
            elif key == "tokenizer.ggml.token_type" and vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                assert et in (4, 5)
                fmt = f"<{cnt}{'I' if et == 4 else 'i'}"
                token_types = list(struct.unpack(fmt, f.read(4 * cnt)))
                need -= 1
            elif key == "tokenizer.ggml.merges" and vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                assert et == 8
                merges = [rstr_bytes().decode("utf-8") for _ in range(cnt)]
                need -= 1
            else:
                skip_val(vt)
            if need == 0:
                break

    if not tokens or not merges:
        raise RuntimeError(f"GGUF missing tokenizer.ggml.tokens/merges: {gguf_path}")
    return tokens, token_types, merges, pre_type


class GGUFBpeTokenizer:
    """Standalone zero-dependency Qwen4 byte-level BPE tokenizer loaded from GGUF."""

    def __init__(self, gguf_path: str | Path):
        tokens, token_types, merges, pre_type = _read_gguf_tokenizer_kv(gguf_path)
        self.pre_type = pre_type
        self.include_marks = pre_type in ("qwen35", "qwen4")
        self.id_to_token: list[str] = tokens
        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(tokens)}

        self.bpe_ranks: dict[tuple[str, str], int] = {}
        ranks = self.bpe_ranks
        for rank, m in enumerate(merges):
            a, b = m.split(" ", 1)
            ranks[(a, b)] = rank

        specials: dict[str, int] = {}
        self.id_to_bytes: list[bytes] = [b""] * len(tokens)
        u2b = _UNI_TO_BYTE
        for tid, tok in enumerate(tokens):
            tt = token_types[tid] if tid < len(token_types) else 1
            if tt in (3, 4):
                specials[tok] = tid
                self.id_to_bytes[tid] = b"" if tt == 3 else tok.encode("utf-8")
            else:
                try:
                    self.id_to_bytes[tid] = bytes(u2b[ch] for ch in tok)
                except KeyError:
                    self.id_to_bytes[tid] = tok.encode("utf-8")

        self.special_to_id = specials
        if specials:
            pat = "|".join(re.escape(s) for s in sorted(specials.keys(), key=len, reverse=True))
            self._special_re = re.compile(f"({pat})")
        else:
            self._special_re = None
        self._bpe_cache: dict[str, list[int]] = {}

    def _bpe_encode_piece(self, piece_uni: str) -> list[int]:
        cached = self._bpe_cache.get(piece_uni)
        if cached is not None:
            return cached
        n = len(piece_uni)
        if n == 1:
            tid = self.token_to_id.get(piece_uni)
            res = [tid] if tid is not None else []
            self._bpe_cache[piece_uni] = res
            return res

        ranks = self.bpe_ranks
        if n <= 32:
            word = list(piece_uni)
            while len(word) > 1:
                best_rank = 1 << 30
                best_pair = None
                for j in range(len(word) - 1):
                    r = ranks.get((word[j], word[j + 1]))
                    if r is not None and r < best_rank:
                        best_rank = r
                        best_pair = (word[j], word[j + 1])
                if best_pair is None:
                    break
                a, b = best_pair
                ab = a + b
                new_word: list[str] = []
                j = 0
                lw = len(word)
                while j < lw:
                    if j + 1 < lw and word[j] == a and word[j + 1] == b:
                        new_word.append(ab)
                        j += 2
                    else:
                        new_word.append(word[j])
                        j += 1
                word = new_word
        else:
            syms = list(piece_uni)
            prev = list(range(-1, n - 1))
            nxt = list(range(1, n)) + [-1]
            alive = [True] * n
            heap: list[tuple[int, int]] = []
            for j in range(n - 1):
                r = ranks.get((syms[j], syms[j + 1]))
                if r is not None:
                    heapq.heappush(heap, (r, j))
            while heap:
                r, j = heapq.heappop(heap)
                if not alive[j]:
                    continue
                k = nxt[j]
                if k == -1 or not alive[k]:
                    continue
                if ranks.get((syms[j], syms[k])) != r:
                    continue
                syms[j] = syms[j] + syms[k]
                alive[k] = False
                kn = nxt[k]
                nxt[j] = kn
                if kn != -1:
                    prev[kn] = j
                pj = prev[j]
                if pj != -1:
                    nr = ranks.get((syms[pj], syms[j]))
                    if nr is not None:
                        heapq.heappush(heap, (nr, pj))
                if kn != -1:
                    nr = ranks.get((syms[j], syms[kn]))
                    if nr is not None:
                        heapq.heappush(heap, (nr, j))
            word = [syms[j] for j in range(n) if alive[j]]

        t2i = self.token_to_id
        res = [t2i[s] for s in word]
        if len(self._bpe_cache) < 65536:
            self._bpe_cache[piece_uni] = res
        return res

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        b2u = _BYTE_TO_UNI
        specials = self.special_to_id

        chunks = (
            self._special_re.split(text)
            if (parse_special and self._special_re is not None)
            else [text]
        )
        for chunk in chunks:
            if not chunk:
                continue
            if parse_special:
                sid = specials.get(chunk)
                if sid is not None:
                    ids.append(sid)
                    continue
            for piece in pretokenize_qwen(chunk, include_marks=self.include_marks):
                piece_uni = "".join(b2u[b] for b in piece.encode("utf-8"))
                ids.extend(self._bpe_encode_piece(piece_uni))
        return ids

    def decode_piece(self, tid: int) -> bytes:
        if 0 <= tid < len(self.id_to_bytes):
            return self.id_to_bytes[tid]
        return b""

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.decode_piece(t) for t in ids).decode("utf-8", errors="replace")
