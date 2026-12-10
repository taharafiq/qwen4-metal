#!/usr/bin/env python3
"""Standalone zero-dependency OpenAI-compatible server for Qwen4-35B-A3B Metal 4 engine.

Uses ONLY Python 3.10+ standard library, build/libqwen4_metal4.dylib, and
scripts/gguf_tokenizer.py. Implements Qwen4's exact Jinja chat template,
reasoning_effort (off/low/high/xhigh), <think> streaming parser, and
<tool_call><function=...><parameter=...> XML tool parser.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import json
import math
import os
import queue
import random
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from gguf_tokenizer import GGUFBpeTokenizer  # noqa: E402

DEFAULT_MODEL  = os.environ.get("QWEN4_MODEL", str(REPO_ROOT / "models" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"))
DEFAULT_MMPROJ = os.environ.get("QWEN4_MMPROJ", "")
STOP_TOKEN_IDS = {248044, 248046}  # <|endoftext|>, <|im_end|>
THINK_END_ID   = 248069            # </think>
IMAGE_PAD_ID   = 248056            # <|image_pad|>


def extract_message_images(messages: list[dict]) -> list[bytes]:
    imgs: list[bytes] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            t = item.get("type")
            if t not in ("image", "image_url", "input_image"):
                continue
            url = item.get("image_url")
            if isinstance(url, dict):
                url = url.get("url", "")
            elif not isinstance(url, str):
                url = item.get("url") or item.get("image") or ""
            if url.startswith("data:") and "," in url:
                imgs.append(base64.b64decode(url.split(",", 1)[1]))
            elif url.startswith("file://"):
                imgs.append(Path(url[7:]).read_bytes())
            elif url and os.path.isfile(url):
                imgs.append(Path(url).read_bytes())
    return imgs


def _render_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("type")
                if t in ("text", "input_text", "output_text"):
                    parts.append(item.get("text") or "")
                elif t in ("image", "image_url", "input_image"):
                    parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                elif t in ("video", "video_url"):
                    parts.append("<|vision_start|><|video_pad|><|vision_end|>")
                elif t in ("audio", "audio_url"):
                    parts.append("<|audio_start|><|audio_pad|><|audio_end|>")
        return "".join(parts)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


def _render_tools(tools: list[dict]) -> str:
    lines = [
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
    ]
    for tool in tools:
        if tool.get("type") == "function" and "function" in tool:
            spec = tool
        elif "function" in tool:
            spec = {"type": "function", "function": tool["function"]}
        else:
            fn_obj = {k: v for k, v in tool.items() if k != "type"}
            spec = {"type": "function", "function": fn_obj}
        lines.append(json.dumps(spec, ensure_ascii=False) + "\n")
    lines.append(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
    )
    return "".join(lines)


def _render_tool_calls(tool_calls: list[dict]) -> str:
    out = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name", "")
        args = fn.get("arguments")
        if isinstance(args, str) and args.strip():
            try:
                args = json.loads(args)
            except Exception:
                pass
        out.append(f"<tool_call>\n<function={name}>\n")
        if isinstance(args, dict):
            for k, v in args.items():
                vs = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                out.append(f"<parameter={k}>\n{vs}\n</parameter>\n")
        out.append("</function>\n</tool_call>")
    return "".join(out)


def render_qwen4_prompt(
    messages: list[dict],
    tools: list[dict] | None = None,
    effort: str = "high",
) -> str:
    if effort in ("none", "off", ""):
        effort = "off"
    elif effort not in ("xhigh", "high", "low", "off"):
        effort = "high"

    parts = [f"<|im_start|>system\nReasoning effort is set to {effort}."]
    if tools:
        parts.append("\n\n" + _render_tools(tools))
    parts.append("<|im_end|>\n")

    for msg in messages:
        role = msg.get("role", "user")
        if role == "developer":
            role = "system"
        if role in ("system", "user"):
            parts.append(f"<|im_start|>{role}\n{_render_content(msg.get('content'))}<|im_end|>\n")
        elif role == "assistant":
            reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            content = _render_content(msg.get("content")).strip()
            tcs = _render_tool_calls(msg["tool_calls"]) if msg.get("tool_calls") else ""
            parts.append(f"<|im_start|>assistant\n<think>{reasoning}</think>{content}{tcs}<|im_end|>\n")
        elif role == "tool":
            parts.append(f"<|im_start|>tool\n{_render_content(msg.get('content'))}\n<|im_end|>\n")

    parts.append("<|im_start|>assistant\n<think>")
    if effort == "off":
        parts.append("</think>")
    return "".join(parts)


_TOOL_CALL_RE = re.compile(
    r"(?:<tool_call>\s*)?<function=([^>\n]+)>\s*(.*?)</function>(?:\s*</tool_call>)?",
    re.S,
)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>", re.S)


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    calls = []
    for idx, m in enumerate(_TOOL_CALL_RE.finditer(text)):
        fname = m.group(1).strip()
        body = m.group(2)
        args: dict[str, Any] = {}
        for pm in _PARAM_RE.finditer(body):
            pk = pm.group(1).strip()
            pv = pm.group(2).strip()
            try:
                args[pk] = json.loads(pv)
            except Exception:
                args[pk] = pv
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "index": idx,
            "type": "function",
            "function": {"name": fname, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    cleaned = _TOOL_CALL_RE.sub("", text).strip()
    return cleaned, calls


class Metal4Runtime:
    def __init__(
        self,
        model_path: str,
        quant: str,
        max_seq: int,
        metal_path: str,
        mmproj_path: str | None = None,
        mtp: int = 2,
        k_verify: int = 8,
        k_draft: int = 8,
        ngram: bool = True,
        moe_p: float = 1.0,
        moe_kmin: int = 4,
    ):
        lib_path = str(REPO_ROOT / "build" / "libqwen4_metal4.dylib")
        self.lib = ctypes.CDLL(lib_path)
        self.lib.qwen4_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p]
        self.lib.qwen4_create.restype = ctypes.c_void_p
        self.lib.qwen4_destroy.argtypes = [ctypes.c_void_p]
        self.lib.qwen4_reset.argtypes = [ctypes.c_void_p]
        self.lib.qwen4_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int]
        self.lib.qwen4_step.restype = ctypes.c_int32
        self.lib.qwen4_get_logits.argtypes = [ctypes.c_void_p]
        self.lib.qwen4_get_logits.restype = ctypes.POINTER(ctypes.c_float)
        self.lib.qwen4_vocab_size.restype = ctypes.c_uint32
        self.lib.qwen4_prefill_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_uint32,
        ]
        self.lib.qwen4_prefill_batch.restype = ctypes.c_int32
        self.lib.qwen4_prefill_cached.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_uint32,
        ]
        self.lib.qwen4_prefill_cached.restype = ctypes.c_int32
        self.lib.qwen4_last_prefix_hit.argtypes = [ctypes.c_void_p]
        self.lib.qwen4_last_prefix_hit.restype = ctypes.c_uint32
        self.lib.qwen4_prefill_embeds.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.c_uint32,
        ]
        self.lib.qwen4_prefill_embeds.restype = ctypes.c_int32
        self.lib.qwen4_load_vision.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        self.lib.qwen4_load_vision.restype = ctypes.c_int
        self.lib.qwen4_encode_image.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.qwen4_encode_image.restype = ctypes.POINTER(ctypes.c_float)
        self.lib.qwen4_spec_round.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.qwen4_spec_round.restype = ctypes.c_uint32
        self.lib.qwen4_set_ngram.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.qwen4_set_moe_topp.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_uint32]
        self.lib.qwen4_set_sampling.argtypes = [
            ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_uint32, ctypes.c_float, ctypes.c_float
        ]
        self.lib.qwen4_get_spec_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]

        self.vocab_size = int(self.lib.qwen4_vocab_size())
        t0 = time.monotonic()
        self.tok = GGUFBpeTokenizer(model_path)
        print(f"[server] Tokenizer loaded in {(time.monotonic()-t0)*1000:.1f} ms (vocab={len(self.tok.id_to_bytes)})", file=sys.stderr)

        self.handle = self.lib.qwen4_create(
            model_path.encode(),
            quant.encode(),
            ctypes.c_uint32(max_seq),
            metal_path.encode(),
        )
        if not self.handle:
            raise RuntimeError("qwen4_create failed")
        self.quant = quant
        self.max_seq = max_seq
        self.mtp = mtp if quant != "q8a" else 0
        self.k_verify = k_verify
        self.k_draft = k_draft
        self.ngram = ngram
        self.lib.qwen4_set_ngram(self.handle, 1 if ngram else 0)
        self.lib.qwen4_set_moe_topp(self.handle, ctypes.c_float(moe_p), ctypes.c_uint32(moe_kmin))
        self.has_vision = False
        if mmproj_path and os.path.isfile(mmproj_path):
            vis_metal = str(REPO_ROOT / "engine" / "qwen4_vision_nax.metal")
            ok = self.lib.qwen4_load_vision(self.handle, mmproj_path.encode(), vis_metal.encode())
            self.has_vision = bool(ok)
        self.lock = threading.Lock()
        self._prompt_cache: list[tuple[str, list[int]]] = []

        # Quick warmup: pre-fault NAX prefill + all 256 MoE weight pages + MTP decode before Request #1!
        tw0 = time.monotonic()
        warm_base = [248045, 846, 198, 27, 325, 29, 12, 248044]
        warm260 = (ctypes.c_int32 * 260)(*[(warm_base[i % 8] + (i * 17) % 1000) for i in range(260)])
        self.lib.qwen4_reset(self.handle)
        if self.mtp > 0:
            nt = self.lib.qwen4_prefill_cached(self.handle, warm260, 260, 1, self.k_draft)
            ob = (ctypes.c_int32 * 8)()
            for _ in range(3):
                nem = self.lib.qwen4_spec_round(self.handle, nt, self.mtp, self.k_verify, self.k_draft, ob)
                nt = ob[nem - 1]
        else:
            self.lib.qwen4_step(self.handle, 248045, 1)
        self.lib.qwen4_reset(self.handle)
        print(f"[server] Warmup done in {(time.monotonic()-tw0)*1000:.0f} ms (mtp={self.mtp}, kv={self.k_verify}, kd={self.k_draft}, ngram={self.ngram})", file=sys.stderr)

    def sample_from_logits(self, temperature: float, top_p: float, top_k: int) -> int:
        ptr = self.lib.qwen4_get_logits(self.handle)
        # Fast Python top-k sampling over 248K floats (only used when temp > 0)
        V = self.vocab_size
        vals = ptr[:V]
        k = max(1, min(top_k if top_k > 0 else 40, V))
        # Find top-k indices
        top_idx = sorted(range(V), key=lambda i: vals[i], reverse=True)[:k]
        mx = vals[top_idx[0]]
        inv_t = 1.0 / max(temperature, 1e-5)
        probs = [math.exp((vals[i] - mx) * inv_t) for i in top_idx]
        s = sum(probs)
        probs = [p / s for p in probs]
        if top_p < 1.0:
            cum = 0.0
            cut = 1
            for j, p in enumerate(probs):
                cum += p
                cut = j + 1
                if cum >= top_p:
                    break
            top_idx = top_idx[:cut]
            probs = probs[:cut]
            s = sum(probs)
            probs = [p / s for p in probs]
        r = random.random()
        acc = 0.0
        for tid, p in zip(top_idx, probs):
            acc += p
            if r <= acc:
                return tid
        return top_idx[-1]

    def encode_prompt_cached(self, prompt_str: str) -> list[int]:
        best_p: str | None = None
        best_ids: list[int] | None = None
        for ps, pids in self._prompt_cache:
            if (
                ps
                and len(prompt_str) > len(ps)
                and prompt_str.startswith(ps)
                and (ps.endswith("</think>") or ps.endswith("<think>") or ps.endswith("<|im_end|>\n"))
                and (best_p is None or len(ps) > len(best_p))
            ):
                best_p = ps
                best_ids = pids
        if best_p is not None and best_ids is not None:
            suffix_ids = self.tok.encode(prompt_str[len(best_p):], parse_special=True)
            ids = best_ids + suffix_ids
        else:
            ids = self.tok.encode(prompt_str, parse_special=True)
        # Keep up to 2 distinct session prefixes (longest + most recent)
        updated = [(prompt_str, ids)]
        for ps, pids in self._prompt_cache:
            if ps != best_p and ps != prompt_str:
                updated.append((ps, pids))
                break
        self._prompt_cache = updated
        return ids

    def generate(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        in_thinking: bool,
        images: list[bytes] | None = None,
        on_piece=None,
        rep_penalty: float = 1.0,
        pres_penalty: float = 0.0,
    ) -> dict[str, Any]:
        with self.lock:
            vision_ms = 0.0
            ext_emb_arr = None
            ext_mask_arr = None
            ext_pos_arr = None

            if images:
                if not self.has_vision:
                    raise RuntimeError("Vision requested but mmproj not loaded")
                encoded_imgs: list[tuple[int, int, bytes]] = []
                for ib in images:
                    mh = ctypes.c_uint32(0)
                    mw = ctypes.c_uint32(0)
                    vms = ctypes.c_double(0.0)
                    raw_buf = (ctypes.c_uint8 * len(ib)).from_buffer_copy(ib)
                    ptr = self.lib.qwen4_encode_image(
                        self.handle, raw_buf, len(ib), ctypes.byref(mh), ctypes.byref(mw), ctypes.byref(vms)
                    )
                    if not ptr:
                        raise RuntimeError("qwen4_encode_image failed")
                    vision_ms += float(vms.value)
                    n_tok = int(mh.value) * int(mw.value)
                    encoded_imgs.append((int(mh.value), int(mw.value), ctypes.string_at(ptr, n_tok * 2048 * 4)))

                # Expand <|image_pad|> tokens + build exact 3D mRoPE (pt, ph, pw) + external embeddings!
                exp_ids: list[int] = []
                pos_thw: list[int] = []
                mask_list: list[int] = []
                img_idx = 0
                cur_t = 0
                for tid in prompt_ids:
                    if tid == IMAGE_PAD_ID and img_idx < len(encoded_imgs):
                        mh_i, mw_i, _ = encoded_imgs[img_idx]
                        t0 = cur_t
                        for r in range(mh_i):
                            for c in range(mw_i):
                                exp_ids.append(IMAGE_PAD_ID)
                                pos_thw.extend((t0, t0 + r, t0 + c))
                                mask_list.append(1)
                        cur_t = t0 + max(mh_i, mw_i)
                        img_idx += 1
                    else:
                        exp_ids.append(tid)
                        pos_thw.extend((cur_t, cur_t, cur_t))
                        mask_list.append(0)
                        cur_t += 1

                n_tot = len(exp_ids)
                emb_buf = bytearray(n_tot * 2048 * 4)
                pos_cursor = 0
                img_idx = 0
                for tid in prompt_ids:
                    if tid == IMAGE_PAD_ID and img_idx < len(encoded_imgs):
                        mh_i, mw_i, ebytes = encoded_imgs[img_idx]
                        nt = mh_i * mw_i
                        start_b = pos_cursor * 2048 * 4
                        emb_buf[start_b : start_b + len(ebytes)] = ebytes
                        pos_cursor += nt
                        img_idx += 1
                    else:
                        pos_cursor += 1

                prompt_ids = exp_ids
                ext_emb_arr  = (ctypes.c_float * (n_tot * 2048)).from_buffer(emb_buf)
                ext_mask_arr = (ctypes.c_uint8 * n_tot)(*mask_list)
                ext_pos_arr  = (ctypes.c_int32 * (n_tot * 3))(*pos_thw)

            t_pf0 = time.monotonic()
            n_prompt = len(prompt_ids)
            use_spec = (self.mtp > 0 and self.quant != "q8a")
            self.lib.qwen4_set_sampling(
                self.handle,
                ctypes.c_float(temperature),
                ctypes.c_float(top_p),
                ctypes.c_uint32(max(0, top_k)),
                ctypes.c_float(rep_penalty),
                ctypes.c_float(pres_penalty),
            )
            next_tok = 0
            lm_mode = 2 if (temperature > 0.0 and not use_spec) else 1

            if ext_emb_arr is not None:
                arr = (ctypes.c_int32 * n_prompt)(*prompt_ids)
                next_tok = int(self.lib.qwen4_prefill_embeds(
                    self.handle, arr, n_prompt, ext_emb_arr, ext_mask_arr, ext_pos_arr,
                    1 if use_spec else 0, self.k_draft
                ))
            elif use_spec:
                arr = (ctypes.c_int32 * n_prompt)(*prompt_ids)
                next_tok = int(self.lib.qwen4_prefill_cached(self.handle, arr, n_prompt, 1, self.k_draft))
            elif temperature == 0.0 and self.quant != "q8a":
                arr = (ctypes.c_int32 * n_prompt)(*prompt_ids)
                next_tok = int(self.lib.qwen4_prefill_cached(self.handle, arr, n_prompt, 0, self.k_draft))
            else:
                if n_prompt > 1 and self.quant != "q8a":
                    arr = (ctypes.c_int32 * (n_prompt - 1))(*prompt_ids[:-1])
                    self.lib.qwen4_prefill_cached(self.handle, arr, n_prompt - 1, 0, self.k_draft)
                    next_tok = int(self.lib.qwen4_step(self.handle, int(prompt_ids[-1]), lm_mode))
                else:
                    self.lib.qwen4_reset(self.handle)
                    for i, tid in enumerate(prompt_ids):
                        is_last = lm_mode if (i + 1 == n_prompt) else 0
                        next_tok = int(self.lib.qwen4_step(self.handle, int(tid), is_last))
                if temperature > 0.0:
                    next_tok = self.sample_from_logits(temperature, top_p, top_k)

            t_pf1 = time.monotonic()
            prompt_ms = (t_pf1 - t_pf0) * 1000.0
            cache_hit = int(self.lib.qwen4_last_prefix_hit(self.handle))

            gen_ids: list[int] = []
            reason_bytes = bytearray()
            content_bytes = bytearray()
            thinking = in_thinking
            finish_reason = "length"

            def _emit_token(tok: int) -> bool:
                nonlocal thinking, finish_reason
                if tok in STOP_TOKEN_IDS:
                    finish_reason = "stop"
                    return False
                gen_ids.append(tok)
                if thinking and tok == THINK_END_ID:
                    thinking = False
                else:
                    piece_b = self.tok.decode_piece(tok)
                    if thinking:
                        reason_bytes.extend(piece_b)
                    else:
                        content_bytes.extend(piece_b)
                    if on_piece is not None:
                        piece_s = piece_b.decode("utf-8", errors="replace")
                        if piece_s:
                            on_piece(thinking, piece_s)
                return len(gen_ids) < max_tokens

            t_dec0 = time.monotonic()
            if use_spec:
                out_buf = (ctypes.c_int32 * 8)()
                if _emit_token(next_tok):
                    while len(gen_ids) < max_tokens:
                        n_em = int(self.lib.qwen4_spec_round(
                            self.handle, int(next_tok), self.mtp, self.k_verify, self.k_draft, out_buf
                        ))
                        stop_now = False
                        for j in range(n_em):
                            t_j = int(out_buf[j])
                            if not _emit_token(t_j):
                                stop_now = True
                                break
                        if stop_now:
                            break
                        next_tok = int(out_buf[n_em - 1])
            else:
                for step_i in range(max_tokens):
                    tok = next_tok
                    if not _emit_token(tok):
                        break
                    if step_i + 1 < max_tokens:
                        next_tok = int(self.lib.qwen4_step(self.handle, int(tok), lm_mode))
                        if temperature > 0.0:
                            next_tok = self.sample_from_logits(temperature, top_p, top_k)

            t_dec1 = time.monotonic()
            dec_ms = (t_dec1 - t_dec0) * 1000.0
            n_gen = len(gen_ids)
            timed_steps = max(n_gen - 1, 1) if n_gen > 1 else 1
            pred_tps = (timed_steps / (dec_ms / 1000.0)) if dec_ms > 0 else 0.0
            pf_tps = (n_prompt / (prompt_ms / 1000.0)) if prompt_ms > 0 else 0.0

            spec_info = {}
            if use_spec:
                r, dr, ac, em = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
                self.lib.qwen4_get_spec_stats(self.handle, ctypes.byref(r), ctypes.byref(dr), ctypes.byref(ac), ctypes.byref(em))
                spec_info = {
                    "spec_rounds": int(r.value),
                    "spec_drafted": int(dr.value),
                    "spec_accepted": int(ac.value),
                    "spec_tok_per_round": round(em.value / max(1, r.value), 2),
                }

            reasoning_str = reason_bytes.decode("utf-8", errors="replace")
            raw_content = content_bytes.decode("utf-8", errors="replace")
            content_str, tool_calls = parse_tool_calls(raw_content)
            if tool_calls and finish_reason == "stop":
                finish_reason = "tool_calls"

            print(
                f"[req] ptoks={n_prompt} cache={cache_hit} pf={prompt_ms:.1f}ms "
                f"ctoks={n_gen} dec={pred_tps:.1f}t/s finish={finish_reason}",
                file=sys.stderr,
                flush=True,
            )
            return {
                "content": content_str,
                "reasoning": reasoning_str,
                "tool_calls": tool_calls,
                "finish_reason": finish_reason,
                "prompt_tokens": n_prompt,
                "completion_tokens": n_gen,
                "timings": {
                    "prompt_n": max(1, n_prompt - cache_hit),
                    "cache_n": cache_hit,
                    "vision_ms": round(vision_ms, 2),
                    "prompt_ms": round(prompt_ms, 2),
                    "prompt_per_second": round(pf_tps, 2),
                    "predicted_n": n_gen,
                    "predicted_ms": round(dec_ms, 2),
                    "predicted_per_second": round(pred_tps, 2),
                    **spec_info,
                },
            }


def _responses_to_messages(req: dict) -> tuple[list[dict], str | None, list[dict] | None]:
    messages: list[dict] = []
    instructions = req.get("instructions")
    if instructions:
        messages.append({"role": "system", "content": instructions})
    inp = req.get("input")
    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if not isinstance(item, dict):
                continue
            itype = item.get("type", "message")
            if itype == "function_call":
                messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": item.get("call_id") or item.get("id") or "call_0",
                        "type": "function",
                        "function": {
                            "name": item.get("name", ""),
                            "arguments": item.get("arguments", "{}"),
                        },
                    }],
                })
            elif itype == "function_call_output":
                out = item.get("output", "")
                messages.append({
                    "role": "tool",
                    "tool_call_id": item.get("call_id", ""),
                    "content": out if isinstance(out, (str, list)) else json.dumps(out, ensure_ascii=False),
                })
            elif itype == "custom_tool_call":
                messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": item.get("call_id") or item.get("id") or "call_0",
                        "type": "function",
                        "function": {
                            "name": item.get("name", ""),
                            "arguments": json.dumps({"input": item.get("input", "")}, ensure_ascii=False),
                        },
                    }],
                })
            elif itype == "custom_tool_call_output":
                out = item.get("output", "")
                messages.append({
                    "role": "tool",
                    "tool_call_id": item.get("call_id", ""),
                    "content": out if isinstance(out, (str, list)) else json.dumps(out, ensure_ascii=False),
                })
            elif "role" in item:
                messages.append({"role": item["role"], "content": item.get("content", "")})
    reasoning_obj = req.get("reasoning") or {}
    effort = reasoning_obj.get("effort") if isinstance(reasoning_obj, dict) else None
    if effort is None:
        effort = req.get("reasoning_effort")
    if effort in ("minimal",):
        effort = "low"
    elif effort in ("medium",):
        effort = "high"
    tools = req.get("tools")
    return messages, effort, tools


def make_handler(rt: Metal4Runtime, model_id: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/health"):
                self._send_json(200, {"status": "ok", "quant": rt.quant})
            elif self.path.startswith("/v1/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": model_id, "object": "model", "owned_by": "qwen4-metal4"}],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))

            if self.path.startswith("/v1/chat/completions"):
                self._handle_chat(req)
            elif self.path.startswith("/v1/responses"):
                self._handle_responses(req)
            else:
                self._send_json(404, {"error": "not found"})

        def _handle_chat(self, req: dict):
            messages = req.get("messages") or []
            tools = req.get("tools")
            kwargs = req.get("chat_template_kwargs") or {}
            effort = req.get("reasoning_effort") or kwargs.get("reasoning_effort")
            if effort is None:
                if kwargs.get("enable_thinking") is False:
                    effort = "off"
                else:
                    effort = "high"
            if effort in ("none", "off"):
                effort = "off"

            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 16384)
            temperature = float(req.get("temperature") if req.get("temperature") is not None else 1.0)
            top_p = float(req.get("top_p") if req.get("top_p") is not None else (0.95 if temperature > 0.0 else 1.0))
            top_k = int(req.get("top_k") if req.get("top_k") is not None else 20)
            rep_penalty = float(req.get("repetition_penalty") if req.get("repetition_penalty") is not None else 1.0)
            pres_penalty = float(req.get("presence_penalty") if req.get("presence_penalty") is not None else 0.0)
            stream = bool(req.get("stream", False))

            images = extract_message_images(messages)
            prompt_str = render_qwen4_prompt(messages, tools=tools, effort=effort)
            prompt_ids = rt.tok.encode(prompt_str, parse_special=True) if images else rt.encode_prompt_cached(prompt_str)
            in_thinking = (effort != "off")
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not stream:
                res = rt.generate(
                    prompt_ids, max_tokens, temperature, top_p, top_k, in_thinking,
                    images=images, rep_penalty=rep_penalty, pres_penalty=pres_penalty,
                )
                msg: dict[str, Any] = {"role": "assistant", "content": res["content"]}
                if res["reasoning"]:
                    msg["reasoning_content"] = res["reasoning"]
                if res["tool_calls"]:
                    msg["tool_calls"] = res["tool_calls"]
                self._send_json(200, {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "message": msg, "finish_reason": res["finish_reason"]}],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                    },
                    "timings": res["timings"],
                })
                return

            # Streaming SSE response
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            # Async SSE writer queue so TCP flush never stalls between Metal command buffers
            sse_q: queue.Queue = queue.Queue()

            def _writer_loop():
                while True:
                    item = sse_q.get()
                    if item is None:
                        break
                    try:
                        self.wfile.write(item)
                        self.wfile.flush()
                    except Exception:
                        break

            writer_th = threading.Thread(target=_writer_loop, daemon=True)
            writer_th.start()

            def write_sse(obj: dict):
                line = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")
                sse_q.put(line)

            # Buffer content if tools are present so XML tool_calls parse cleanly
            has_tools = bool(tools)

            def on_piece(is_think: bool, txt: str):
                if not is_think and has_tools:
                    return
                delta = {"reasoning_content": txt} if is_think else {"content": txt}
                write_sse({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })

            res = rt.generate(
                prompt_ids, max_tokens, temperature, top_p, top_k, in_thinking,
                images=images, on_piece=on_piece, rep_penalty=rep_penalty, pres_penalty=pres_penalty,
            )

            if has_tools:
                final_delta: dict[str, Any] = {}
                if res["content"]:
                    final_delta["content"] = res["content"]
                if res["tool_calls"]:
                    final_delta["tool_calls"] = res["tool_calls"]
                if final_delta:
                    write_sse({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": final_delta, "finish_reason": None}],
                    })

            write_sse({
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": res["finish_reason"]}],
                "usage": {
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                },
                "timings": res["timings"],
            })
            sse_q.put(b"data: [DONE]\n\n")
            sse_q.put(None)
            writer_th.join(timeout=10)

        def _handle_responses(self, req: dict):
            messages, effort, tools = _responses_to_messages(req)
            if effort is None:
                effort = "high"
            if effort in ("none", "off"):
                effort = "off"

            max_tokens = int(req.get("max_output_tokens") or req.get("max_tokens") or 16384)
            temperature = float(req.get("temperature") if req.get("temperature") is not None else 1.0)
            top_p = float(req.get("top_p") if req.get("top_p") is not None else 0.95)
            top_k = int(req.get("top_k") if req.get("top_k") is not None else 20)
            rep_penalty = float(req.get("repetition_penalty") if req.get("repetition_penalty") is not None else 1.0)
            pres_penalty = float(req.get("presence_penalty") if req.get("presence_penalty") is not None else 0.0)
            stream = bool(req.get("stream", False))

            images = extract_message_images(messages)
            prompt_str = render_qwen4_prompt(messages, tools=tools, effort=effort)
            prompt_ids = rt.tok.encode(prompt_str, parse_special=True) if images else rt.encode_prompt_cached(prompt_str)
            in_thinking = (effort != "off")
            resp_id = f"resp_{uuid.uuid4().hex[:12]}"
            msg_id = f"msg_{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            has_tools = bool(tools)

            if not stream:
                res = rt.generate(
                    prompt_ids, max_tokens, temperature, top_p, top_k, in_thinking,
                    images=images, rep_penalty=rep_penalty, pres_penalty=pres_penalty,
                )
                full_text = res["content"]
                output_items: list[dict[str, Any]] = []
                if full_text or not res["tool_calls"]:
                    output_items.append({
                        "id": msg_id,
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": full_text, "annotations": []}],
                    })
                for tc in res["tool_calls"]:
                    output_items.append({
                        "id": f"fc_{uuid.uuid4().hex[:10]}",
                        "type": "function_call",
                        "status": "completed",
                        "call_id": tc["id"],
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    })
                self._send_json(200, {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created,
                    "status": "completed",
                    "model": model_id,
                    "output": output_items,
                    "output_text": full_text,
                    "usage": {
                        "input_tokens": res["prompt_tokens"],
                        "input_tokens_details": {"cached_tokens": res["timings"]["cache_n"]},
                        "output_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                    },
                    "timings": res["timings"],
                })
                return

            # Streaming SSE response (OpenAI Responses API wire format for Codex)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            sse_q: queue.Queue = queue.Queue()

            def _writer_loop():
                while True:
                    item = sse_q.get()
                    if item is None:
                        break
                    try:
                        self.wfile.write(item)
                        self.wfile.flush()
                    except Exception:
                        break

            writer_th = threading.Thread(target=_writer_loop, daemon=True)
            writer_th.start()

            def send_ev(ev_type: str, payload: dict):
                line = f"event: {ev_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                sse_q.put(line)

            send_ev("response.created", {
                "type": "response.created",
                "response": {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created,
                    "status": "in_progress",
                    "model": model_id,
                    "output": [],
                },
            })

            msg_started = {"v": False}

            def on_piece(is_think: bool, txt: str):
                if is_think or has_tools or not txt:
                    return
                if not msg_started["v"]:
                    msg_started["v"] = True
                    send_ev("response.output_item.added", {
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {"id": msg_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []},
                    })
                    send_ev("response.content_part.added", {
                        "type": "response.content_part.added",
                        "item_id": msg_id,
                        "output_index": 0,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    })
                send_ev("response.output_text.delta", {
                    "type": "response.output_text.delta",
                    "item_id": msg_id,
                    "output_index": 0,
                    "content_index": 0,
                    "delta": txt,
                })

            res = rt.generate(
                prompt_ids, max_tokens, temperature, top_p, top_k, in_thinking,
                images=images, on_piece=on_piece, rep_penalty=rep_penalty, pres_penalty=pres_penalty,
            )

            full_text = res["content"]
            output_items = []
            if full_text or not res["tool_calls"]:
                if not msg_started["v"]:
                    msg_started["v"] = True
                    send_ev("response.output_item.added", {
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {"id": msg_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []},
                    })
                    send_ev("response.content_part.added", {
                        "type": "response.content_part.added",
                        "item_id": msg_id,
                        "output_index": 0,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    })
                    if full_text:
                        send_ev("response.output_text.delta", {
                            "type": "response.output_text.delta",
                            "item_id": msg_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": full_text,
                        })
                part = {"type": "output_text", "text": full_text, "annotations": []}
                item = {"id": msg_id, "type": "message", "status": "completed", "role": "assistant", "content": [part]}
                output_items.append(item)
                send_ev("response.output_text.done", {
                    "type": "response.output_text.done",
                    "item_id": msg_id,
                    "output_index": 0,
                    "content_index": 0,
                    "text": full_text,
                })
                send_ev("response.content_part.done", {
                    "type": "response.content_part.done",
                    "item_id": msg_id,
                    "output_index": 0,
                    "content_index": 0,
                    "part": part,
                })
                send_ev("response.output_item.done", {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": item,
                })

            for tc in res["tool_calls"]:
                fc_idx = len(output_items)
                fc_item = {
                    "id": f"fc_{uuid.uuid4().hex[:10]}",
                    "type": "function_call",
                    "status": "completed",
                    "call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                }
                output_items.append(fc_item)
                send_ev("response.output_item.added", {
                    "type": "response.output_item.added",
                    "output_index": fc_idx,
                    "item": {**fc_item, "status": "in_progress", "arguments": ""},
                })
                send_ev("response.function_call_arguments.done", {
                    "type": "response.function_call_arguments.done",
                    "item_id": fc_item["id"],
                    "output_index": fc_idx,
                    "arguments": fc_item["arguments"],
                })
                send_ev("response.output_item.done", {
                    "type": "response.output_item.done",
                    "output_index": fc_idx,
                    "item": fc_item,
                })

            send_ev("response.completed", {
                "type": "response.completed",
                "response": {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created,
                    "status": "completed",
                    "model": model_id,
                    "output": output_items,
                    "output_text": full_text,
                    "usage": {
                        "input_tokens": res["prompt_tokens"],
                        "input_tokens_details": {"cached_tokens": res["timings"]["cache_n"]},
                        "output_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                    },
                    "timings": res["timings"],
                },
            })
            sse_q.put(None)
            writer_th.join(timeout=10)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mmproj", default=DEFAULT_MMPROJ)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--quant", default="q4a_ud",
                    choices=["q8a", "q4a_ud", "q4a_lm8", "q4a", "q4a_moelm2", "q4a_moemix", "q4a_moelm3"])
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--port", type=int, default=8004)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--metal", default=str(REPO_ROOT / "engine" / "qwen4_kernels.metal"))
    ap.add_argument("--model-id", default="qwen4-35b-a3b")
    ap.add_argument("--mtp", type=int, default=2)
    ap.add_argument("--k-verify", type=int, default=8)
    ap.add_argument("--k-draft", type=int, default=8)
    ap.add_argument("--moe-p", type=float, default=1.0)
    ap.add_argument("--moe-kmin", type=int, default=4)
    ap.add_argument("--no-ngram", action="store_true")
    args = ap.parse_args()

    rt = Metal4Runtime(
        args.model,
        args.quant,
        args.ctx,
        args.metal,
        mmproj_path=(None if args.no_vision else args.mmproj),
        mtp=args.mtp,
        k_verify=args.k_verify,
        k_draft=args.k_draft,
        ngram=(not args.no_ngram),
        moe_p=args.moe_p,
        moe_kmin=args.moe_kmin,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(rt, args.model_id))
    print(f"[server] Listening on http://{args.host}:{args.port}/v1 (quant={args.quant}, ctx={args.ctx})", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
