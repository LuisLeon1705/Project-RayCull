#!/usr/bin/env python3
"""Puente HTTP ligero compatible con OpenAI y Ollama sobre el binario `raycull`.

Expone:
  - OpenAI:  GET /v1/models, GET /v1/models/<id>, POST /v1/chat/completions, POST /v1/completions
  - Ollama:  GET /api/tags, POST /api/show, GET /api/version, POST /api/chat, POST /api/generate
  - Salud:   GET /health

Envuelve `target/release/raycull longctx` sin modificar el motor en Rust y reenvía los flags de
RayCull (`--sector-size`, `--sector-topk`, `--ticket-index`, `--vram-layers`, `--hot`, `--k8-layers`,
`--top-blocks`, `--layer-blocks`, etc.), serializando las llamadas GPU mediante un lock para evitar OOM.

Ejemplo:
  python py/raycull_serve.py --model models/qwen25-7b-1m-q4 ^
    --index models/raycull_tokidx_qwen25_7b_1m_d16.safetensors ^
    --ticket-index models/raycull_tokidx_qwen25_7b_1m_d32.safetensors ^
    --sector-size 64 --sector-topk 512 --hot 8192 --top-blocks 128 ^
    --layer-blocks 12-20:256 --k8-layers 14-22 --port 8080
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = ROOT / "target" / "release" / ("raycull.exe" if os.name == "nt" else "raycull")
DEFAULT_MODEL = ROOT / "models" / "qwen25-7b-1m-q4"
DEFAULT_INDEX_7B = ROOT / "models" / "raycull_tokidx_qwen25_7b_1m_d16.safetensors"

_RE_TOKENS = re.compile(r"^tokens:\s*\[([^\]]*)\]", re.MULTILINE)
_RE_PREFILL = re.compile(r"prefill\s+\w+\s+([0-9.]+)\s+s\s+\(([0-9.]+)\s+tok/s")
_RE_DECODE = re.compile(r"^decode\s+([0-9.]+)\s+tok/s", re.MULTILINE)
_RE_VRAM = re.compile(r"VRAM decode\s+([0-9.]+)\s+GiB")


def _utc_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _flatten_content(content: Any) -> str:
    """Normaliza `content` (str o lista multimodal estilo OpenAI) a texto plano."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def _normalize_stop(stop: Any) -> list[str]:
    if not stop:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    if isinstance(stop, list):
        return [str(s) for s in stop if s]
    return []


class RayCullEngine:
    """Envoltura serializada del binario `raycull` con tokenizador HF y plantilla de chat."""

    def __init__(self, args: argparse.Namespace):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "falta el paquete `tokenizers` (instala con `pip install tokenizers` o usa `py/.venv`)"
            ) from exc

        self.bin_path = Path(args.bin).resolve()
        if not self.bin_path.is_file():
            raise FileNotFoundError(
                f"binario raycull no encontrado en {self.bin_path} (compila con `cargo build --release -p raycull-engine`)"
            )

        self.model_dir = Path(args.model).resolve()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"directorio de modelo no encontrado: {self.model_dir}")

        tok_file = self.model_dir / "tokenizer.json"
        if not tok_file.is_file():
            raise FileNotFoundError(f"tokenizer.json no encontrado en {self.model_dir}")

        self.tokenizer = Tokenizer.from_file(str(tok_file))
        self.model_cfg = self._load_json(self.model_dir / "config.json")
        self.gen_cfg = self._load_json(self.model_dir / "generation_config.json")
        self.model_name = args.model_name or self.model_dir.name
        self.default_system = args.system_prompt or ""
        self.default_max_tokens = max(2, int(args.max_tokens))
        self.max_tokens_cap = max(self.default_max_tokens, int(args.max_tokens_cap))
        self.timeout = int(args.timeout)
        self.verbose = bool(args.verbose)
        self.chat_style = self._detect_chat_style(args.chat_template)
        self.eos_ids = self._collect_eos_ids()
        self.eos_strings = self._collect_eos_strings()
        self.base_cmd = self._build_base_cmd(args)
        self.context_length = int(self.model_cfg.get("max_position_embeddings", 131072))
        self.gpu_lock = threading.Lock()

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        if path.is_file():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _detect_chat_style(self, requested: str) -> str:
        if requested != "auto":
            return requested
        mtype = str(self.model_cfg.get("model_type", "")).lower()
        if "llama" in mtype or self.tokenizer.token_to_id("<|start_header_id|>") is not None:
            return "llama3"
        if self.tokenizer.token_to_id("<|im_start|>") is not None or "qwen" in mtype:
            return "chatml"
        return "chatml"

    def _collect_eos_ids(self) -> set[int]:
        ids: set[int] = set()
        for cfg in (self.model_cfg, self.gen_cfg):
            val = cfg.get("eos_token_id")
            if isinstance(val, int):
                ids.add(val)
            elif isinstance(val, list):
                for x in val:
                    if isinstance(x, int):
                        ids.add(x)
        specials = {
            tok.content: tid
            for tid, tok in self.tokenizer.get_added_tokens_decoder().items()
            if getattr(tok, "special", False)
        }
        candidates = ("<|eot_id|>", "<|end_of_text|>") if self.chat_style == "llama3" else ("<|im_end|>", "<|endoftext|>")
        for tok in (*candidates, "</s>"):
            if tok in specials:
                ids.add(int(specials[tok]))
        return ids

    def _collect_eos_strings(self) -> list[str]:
        if self.chat_style == "llama3":
            return ["<|eot_id|>", "<|end_of_text|>"]
        if self.chat_style == "chatml":
            return ["<|im_end|>", "<|endoftext|>"]
        return []

    def _build_base_cmd(self, a: argparse.Namespace) -> list[str]:
        cmd = [str(self.bin_path), "longctx", f"--model={self.model_dir}"]
        idx_path = a.index
        if not idx_path and not a.dense and self.model_dir == DEFAULT_MODEL.resolve() and DEFAULT_INDEX_7B.is_file():
            idx_path = str(DEFAULT_INDEX_7B)
        if idx_path:
            p = Path(idx_path).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"índice --index no encontrado: {p}")
            cmd.append(f"--index={p}")
        if a.ticket_index:
            p = Path(a.ticket_index).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"índice auxiliar --ticket-index no encontrado: {p}")
            cmd.append(f"--ticket-index={p}")

        kv_flags = [
            ("sector-size", a.sector_size),
            ("sector-topk", a.sector_topk),
            ("vram-layers", a.vram_layers),
            ("hot", a.hot),
            ("k8-layers", a.k8_layers),
            ("top-blocks", a.top_blocks),
            ("ptop-blocks", a.ptop_blocks),
            ("layer-blocks", a.layer_blocks),
            ("layer-pblocks", a.layer_pblocks),
            ("keep", a.keep),
            ("pkeep", a.pkeep),
            ("prefill", a.prefill),
            ("dca", a.dca),
            ("yarn", a.yarn),
            ("cmax", a.cmax),
            ("threads", a.threads),
            ("promote", a.promote),
            ("nmax", a.nmax),
            ("preset", a.preset),
        ]
        for key, val in kv_flags:
            if val is not None and val != "":
                cmd.append(f"--{key}={val}")
        if a.vram:
            cmd.append("--vram=1")
        if a.dense:
            cmd.append("--dense=1")
        for extra in a.extra_arg or []:
            cmd.append(extra)
        return cmd

    def format_messages(self, messages: list[dict[str, Any]]) -> str:
        msgs = list(messages)
        if self.default_system and not any(m.get("role") == "system" for m in msgs):
            msgs.insert(0, {"role": "system", "content": self.default_system})

        if self.chat_style == "raw":
            return "\n".join(_flatten_content(m.get("content")) for m in msgs)

        if self.chat_style == "llama3":
            out = ["<|begin_of_text|>"]
            for m in msgs:
                role = str(m.get("role", "user"))
                if role == "developer":
                    role = "system"
                text = _flatten_content(m.get("content"))
                out.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>")
            out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            return "".join(out)

        # ChatML (Qwen2.5 / DeepSeek / por defecto)
        out = []
        for m in msgs:
            role = str(m.get("role", "user"))
            if role == "developer":
                role = "system"
            text = _flatten_content(m.get("content"))
            out.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
        out.append("<|im_start|>assistant\n")
        return "".join(out)

    def encode(self, prompt: str) -> list[int]:
        ids = list(self.tokenizer.encode(prompt, add_special_tokens=False).ids)
        if not ids:
            fallback = self.model_cfg.get("bos_token_id", 151643)
            ids = [int(fallback)]
        return ids

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        req_max = self.default_max_tokens if max_tokens is None else max(1, int(max_tokens))
        ngen = max(2, min(req_max, self.max_tokens_cap))
        prompt_ids = self.encode(prompt)
        stop_seqs = _normalize_stop(stop) + self.eos_strings

        t0 = time.perf_counter()
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", prefix="raycull_req_", delete=False, encoding="utf-8"
            ) as tf:
                json.dump({"ids": prompt_ids, "answer": "", "depth": 0.0}, tf)
                tmp_path = tf.name

            cmd = [*self.base_cmd, f"--file={tmp_path}", f"--gen={ngen}"]
            if self.verbose:
                print(f"[raycull] exec ({len(prompt_ids)} prompt toks, gen={ngen}): {' '.join(cmd)}", flush=True)

            with self.gpu_lock:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout,
                    cwd=str(ROOT),
                )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        total_s = time.perf_counter() - t0
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        if proc.returncode != 0:
            msg = (stderr.strip() or stdout.strip() or f"raycull salió con código {proc.returncode}")
            raise RuntimeError(msg)

        m_tok = _RE_TOKENS.search(stdout)
        if not m_tok:
            raise RuntimeError(f"no se encontró la línea `tokens: [...]` en la salida de raycull:\n{stdout[-600:]}")
        raw_str = m_tok.group(1).strip()
        raw_ids = [int(x.strip()) for x in raw_str.split(",") if x.strip()]

        # Recorta en el primer EOS o en el límite pedido por el cliente
        kept_ids: list[int] = []
        hit_eos = False
        for tid in raw_ids[:req_max]:
            if tid in self.eos_ids:
                hit_eos = True
                break
            kept_ids.append(tid)

        text = self.tokenizer.decode(kept_ids, skip_special_tokens=True)
        hit_stop = False
        if stop_seqs:
            cut_idx: int | None = None
            for seq in stop_seqs:
                pos = text.find(seq)
                if pos != -1 and (cut_idx is None or pos < cut_idx):
                    cut_idx = pos
            if cut_idx is not None:
                text = text[:cut_idx]
                hit_stop = True

        finish_reason = "stop" if (hit_eos or hit_stop) else "length"

        m_pre = _RE_PREFILL.search(stdout)
        m_dec = _RE_DECODE.search(stdout)
        m_vram = _RE_VRAM.search(stdout)
        prefill_s = float(m_pre.group(1)) if m_pre else 0.0
        decode_tps = float(m_dec.group(1)) if m_dec else 0.0
        eval_s = (max(len(raw_ids) - 1, 1) / decode_tps) if decode_tps > 0 else max(total_s - prefill_s, 0.0)

        if self.verbose:
            vram_txt = f" · VRAM {m_vram.group(1)} GiB" if m_vram else ""
            print(
                f"[raycull] ok: prompt={len(prompt_ids)} · gen={len(kept_ids)} ({finish_reason}) · "
                f"total={total_s:.2f}s · decode={decode_tps:.1f} tok/s{vram_txt}",
                flush=True,
            )

        return {
            "text": text,
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(kept_ids),
            "total_tokens": len(prompt_ids) + len(kept_ids),
            "finish_reason": finish_reason,
            "total_ns": int(total_s * 1e9),
            "prefill_ns": int(prefill_s * 1e9),
            "eval_ns": int(eval_s * 1e9),
            "decode_tok_s": decode_tps,
        }


def make_handler(engine: RayCullEngine) -> type[BaseHTTPRequestHandler]:
    class RayCullHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            if engine.verbose:
                super().log_message(fmt, *args)

        def _cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_error_json(self, code: int, message: str, err_type: str = "server_error") -> None:
            self._send_json(code, {"error": {"message": message, "type": err_type}})

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _model_entry_openai(self) -> dict[str, Any]:
            return {
                "id": engine.model_name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "raycull",
                "context_length": engine.context_length,
            }

        def _model_entry_ollama(self) -> dict[str, Any]:
            return {
                "name": engine.model_name,
                "model": engine.model_name,
                "modified_at": _utc_iso(),
                "size": 0,
                "digest": "raycull-local",
                "details": {
                    "format": "raycull_q4g128",
                    "family": str(engine.model_cfg.get("model_type", "qwen2")),
                    "parameter_size": f"{engine.model_cfg.get('num_hidden_layers', '?')}L",
                    "quantization_level": "Q4_G128",
                },
            }

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path in ("/", "/health"):
                self._send_json(200, {"status": "ok", "engine": "raycull", "model": engine.model_name})
                return
            if path == "/api/version":
                self._send_json(200, {"version": "0.5.0-raycull"})
                return
            if path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [self._model_entry_openai()]})
                return
            if path.startswith("/v1/models/"):
                self._send_json(200, self._model_entry_openai())
                return
            if path == "/api/tags":
                self._send_json(200, {"models": [self._model_entry_ollama()]})
                return
            self._send_error_json(404, f"ruta no encontrada: {path}", "not_found")

        def do_POST(self) -> None:
            path = urlparse(self.path).path.rstrip("/")
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_error_json(400, f"JSON inválido: {exc}", "invalid_request_error")
                return

            try:
                if path == "/v1/chat/completions":
                    self._handle_openai_chat(body)
                elif path == "/v1/completions":
                    self._handle_openai_completion(body)
                elif path == "/api/chat":
                    self._handle_ollama_chat(body)
                elif path == "/api/generate":
                    self._handle_ollama_generate(body)
                elif path == "/api/show":
                    self._handle_ollama_show()
                else:
                    self._send_error_json(404, f"ruta no encontrada: {path}", "not_found")
            except subprocess.TimeoutExpired:
                self._send_error_json(504, f"timeout ejecutando raycull (>{engine.timeout}s)", "timeout_error")
            except ValueError as exc:
                self._send_error_json(400, str(exc), "invalid_request_error")
            except Exception as exc:
                self._send_error_json(500, str(exc), "server_error")

        def _handle_ollama_show(self) -> None:
            self._send_json(
                200,
                {
                    "modelfile": f"FROM {engine.model_dir}",
                    "details": self._model_entry_ollama()["details"],
                    "model_info": {
                        "general.architecture": engine.model_cfg.get("model_type", "qwen2"),
                        "general.context_length": engine.context_length,
                    },
                },
            )

        def _handle_openai_chat(self, body: dict[str, Any]) -> None:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("`messages` debe ser una lista no vacía")
            model_id = str(body.get("model") or engine.model_name)
            max_tok = body.get("max_completion_tokens") or body.get("max_tokens")
            stop = _normalize_stop(body.get("stop"))
            stream = bool(body.get("stream", False))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))

            prompt = engine.format_messages(messages)
            res = engine.generate(prompt, max_tokens=max_tok, stop=stop)
            cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            usage = {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["total_tokens"],
            }

            if not stream:
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res["text"]},
                                "finish_reason": res["finish_reason"],
                            }
                        ],
                        "usage": usage,
                    },
                )
                return

            chunks: list[bytes] = []
            def emit(obj: dict[str, Any]) -> None:
                chunks.append(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))

            emit({
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": res["text"]}, "finish_reason": None}],
            })
            final_chunk: dict[str, Any] = {
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": res["finish_reason"]}],
            }
            if include_usage:
                final_chunk["usage"] = usage
            emit(final_chunk)
            chunks.append(b"data: [DONE]\n\n")
            payload = b"".join(chunks)

            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _handle_openai_completion(self, body: dict[str, Any]) -> None:
            prompt = _flatten_content(body.get("prompt", ""))
            if not prompt:
                raise ValueError("`prompt` no puede estar vacío")
            model_id = str(body.get("model") or engine.model_name)
            max_tok = body.get("max_tokens")
            stop = _normalize_stop(body.get("stop"))
            stream = bool(body.get("stream", False))
            res = engine.generate(prompt, max_tokens=max_tok, stop=stop)
            cid = f"cmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            usage = {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["total_tokens"],
            }
            if not stream:
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "text": res["text"], "finish_reason": res["finish_reason"]}],
                        "usage": usage,
                    },
                )
                return
            payload = (
                f"data: {json.dumps({'id': cid, 'object': 'text_completion', 'created': created, 'model': model_id, 'choices': [{'index': 0, 'text': res['text'], 'finish_reason': res['finish_reason']}]}, ensure_ascii=False)}\n\n"
                "data: [DONE]\n\n"
            ).encode("utf-8")
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _handle_ollama_chat(self, body: dict[str, Any]) -> None:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("`messages` debe ser una lista no vacía")
            model_id = str(body.get("model") or engine.model_name)
            opts = body.get("options") or {}
            max_tok = opts.get("num_predict") or body.get("max_tokens")
            stop = _normalize_stop(opts.get("stop") or body.get("stop"))
            # En Ollama `/api/chat` usa stream=true por defecto si no se especifica
            stream = bool(body.get("stream", True))

            prompt = engine.format_messages(messages)
            res = engine.generate(prompt, max_tokens=max_tok, stop=stop)
            now = _utc_iso()
            meta = {
                "done_reason": res["finish_reason"],
                "total_duration": res["total_ns"],
                "load_duration": 0,
                "prompt_eval_count": res["prompt_tokens"],
                "prompt_eval_duration": res["prefill_ns"],
                "eval_count": res["completion_tokens"],
                "eval_duration": res["eval_ns"],
            }

            if not stream:
                self._send_json(
                    200,
                    {
                        "model": model_id,
                        "created_at": now,
                        "message": {"role": "assistant", "content": res["text"]},
                        "done": True,
                        **meta,
                    },
                )
                return

            lines = [
                json.dumps(
                    {
                        "model": model_id,
                        "created_at": now,
                        "message": {"role": "assistant", "content": res["text"]},
                        "done": False,
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "model": model_id,
                        "created_at": now,
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        **meta,
                    },
                    ensure_ascii=False,
                ),
            ]
            payload = ("\n".join(lines) + "\n").encode("utf-8")
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _handle_ollama_generate(self, body: dict[str, Any]) -> None:
            prompt = _flatten_content(body.get("prompt", ""))
            if not prompt:
                raise ValueError("`prompt` no puede estar vacío")
            system = _flatten_content(body.get("system", ""))
            raw_mode = bool(body.get("raw", False))
            if not raw_mode:
                msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
                prompt = engine.format_messages(msgs)
            model_id = str(body.get("model") or engine.model_name)
            opts = body.get("options") or {}
            max_tok = opts.get("num_predict") or body.get("max_tokens")
            stop = _normalize_stop(opts.get("stop") or body.get("stop"))
            stream = bool(body.get("stream", True))

            res = engine.generate(prompt, max_tokens=max_tok, stop=stop)
            now = _utc_iso()
            meta = {
                "done_reason": res["finish_reason"],
                "total_duration": res["total_ns"],
                "load_duration": 0,
                "prompt_eval_count": res["prompt_tokens"],
                "prompt_eval_duration": res["prefill_ns"],
                "eval_count": res["completion_tokens"],
                "eval_duration": res["eval_ns"],
            }
            if not stream:
                self._send_json(
                    200,
                    {"model": model_id, "created_at": now, "response": res["text"], "done": True, **meta},
                )
                return
            lines = [
                json.dumps({"model": model_id, "created_at": now, "response": res["text"], "done": False}, ensure_ascii=False),
                json.dumps({"model": model_id, "created_at": now, "response": "", "done": True, **meta}, ensure_ascii=False),
            ]
            payload = ("\n".join(lines) + "\n").encode("utf-8")
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return RayCullHandler


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Puente HTTP compatible con OpenAI (/v1/chat/completions, /v1/models) y Ollama (/api/chat) sobre `raycull`."
    )
    ap.add_argument("--host", default="127.0.0.1", help="dirección de escucha (por defecto 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="puerto HTTP (por defecto 8080; usa 11434 para puerto estándar Ollama)")
    ap.add_argument("--bin", default=str(DEFAULT_BIN), help="ruta al binario release de raycull")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="directorio del modelo (config.json + tokenizer.json + pesos)")
    ap.add_argument("--model-name", default=None, help="nombre público del modelo en /v1/models y /api/tags")
    ap.add_argument("--index", default=None, help="índice primario raycull-tokidx-v1 (.safetensors)")
    ap.add_argument("--ticket-index", default=None, help="índice auxiliar para tickets bbox híbridos (p. ej. d=32)")
    ap.add_argument("--sector-size", type=int, default=None, help="tamaño de sector en tokens (múltiplo de 16 y >= 64)")
    ap.add_argument("--sector-topk", type=int, default=None, help="Top-M sectores en Etapa 1 (por defecto 512 en raycull)")
    ap.add_argument("--vram-layers", type=int, default=None, help="capas residentes en VRAM (el resto streamea desde RAM pinned)")
    ap.add_argument("--hot", type=int, default=None, help="capacidad de la caché caliente en VRAM (tokens/unidad)")
    ap.add_argument("--k8-layers", default=None, help="rango de capas con alta precisión de K (p. ej. 14-22)")
    ap.add_argument("--top-blocks", type=int, default=None, help="presupuesto fijo de bloques lejanos en decode")
    ap.add_argument("--ptop-blocks", type=int, default=None, help="presupuesto fijo de bloques lejanos en prefill disperso")
    ap.add_argument("--layer-blocks", default=None, help="presupuesto de decode por capa (p. ej. 12-20:256)")
    ap.add_argument("--layer-pblocks", default=None, help="presupuesto de prefill por capa (p. ej. 14-22:512)")
    ap.add_argument("--keep", type=float, default=None, help="fracción de bloques lejanos en decode")
    ap.add_argument("--pkeep", type=float, default=None, help="fracción de bloques lejanos en prefill disperso")
    ap.add_argument("--prefill", default="sparse", choices=["sparse", "dense"], help="modo de prefill TC")
    ap.add_argument("--dca", default=None, choices=["auto", "on", "off"], help="política Dual Chunk Attention")
    ap.add_argument("--yarn", type=float, default=None, help="factor YaRN manual")
    ap.add_argument("--cmax", type=int, default=None, help="trozo de prefill (tokens)")
    ap.add_argument("--threads", type=int, default=None, help="hilos CPU del nivel frío AVX2")
    ap.add_argument("--promote", type=int, default=None, help="máximo de bloques promovidos por paso y cabeza")
    ap.add_argument("--nmax", type=int, default=None, help="capacidad máxima de caché KV a reservar")
    ap.add_argument("--preset", default=None, help="preset del motor (por defecto sparse-all)")
    ap.add_argument("--vram", action="store_true", help="mantener KV en VRAM sin nivel frío en RAM")
    ap.add_argument("--dense", action="store_true", help="atención densa completa sin índice")
    ap.add_argument("--extra-arg", action="append", default=[], help="flag adicional crudo para raycull (repetible)")
    ap.add_argument("--chat-template", default="auto", choices=["auto", "chatml", "llama3", "raw"])
    ap.add_argument("--system-prompt", default="", help="prompt de sistema por defecto si el cliente no envía uno")
    ap.add_argument("--max-tokens", type=int, default=256, help="tokens a generar por defecto si la petición omite max_tokens")
    ap.add_argument("--max-tokens-cap", type=int, default=2048, help="techo de seguridad de tokens por petición")
    ap.add_argument("--timeout", type=int, default=900, help="timeout por petición en segundos")
    ap.add_argument("--verbose", action="store_true", help="imprime comandos, logs HTTP y telemetría de cada petición")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    engine = RayCullEngine(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"RayCull HTTP bridge escuchando en http://{args.host}:{args.port}\n"
        f"  modelo   : {engine.model_name} ({engine.model_dir})\n"
        f"  plantilla: {engine.chat_style} · contexto máx={engine.context_length} · eos={sorted(engine.eos_ids)}\n"
        f"  comando  : {' '.join(engine.base_cmd)}\n"
        f"  rutas    : GET /v1/models · POST /v1/chat/completions · GET /api/tags · POST /api/chat · GET /health",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDeteniendo RayCull HTTP bridge...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
