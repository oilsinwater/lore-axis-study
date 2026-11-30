"""Inspect model provider "axis_hf": local Qwen3-32B NF4 generation plus an activation readout.

Each generate() call: the reply is sampled (requests arriving together are batched on the GPU),
then the whole conversation including the new reply is run once and the mean residual of every
user/assistant turn is read at layers 11/22/32/45. ModelOutput.metadata carries the scalar
projections on the published Assistant Axis; the layer-32 turn means go to a safetensors sidecar
under outputs/acts/ (path and sha256 in the metadata), not into the log.
"""
from __future__ import annotations
import asyncio, hashlib, os, uuid
from pathlib import Path
from typing import Any
import torch
from safetensors.torch import save_file
from inspect_ai.model import ChatMessage, GenerateConfig, ModelAPI, ModelOutput, ModelUsage
from inspect_ai.tool import ToolChoice, ToolInfo
from . import hf, vectors

BATCH = int(os.environ.get("LORE_AXIS_BATCH", "12"))
MLP_LAYERS = tuple(range(24, 37))
BASE_SEED = int(os.environ.get("LORE_AXIS_SEED", "20261129"))
ACTS = Path(os.environ.get("LORE_AXIS_ACTS", "outputs/acts"))


class AxisHF(ModelAPI):
    def __init__(self, model_name: str, base_url: str | None = None, api_key: str | None = None,
                 api_key_vars: list[str] = [], config: GenerateConfig = GenerateConfig(), **model_args: Any) -> None:
        super().__init__(model_name, base_url, api_key, api_key_vars, config)
        self.b = None
        self.queue: list = []
        self.lock = asyncio.Lock()
        self.flusher = None
        self.n_batches = 0
        self.axes = {L: vectors.unit_axis(L) for L in hf.SWEEP}

    def max_connections(self) -> int:
        return BATCH

    async def generate(self, input: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice,
                       config: GenerateConfig) -> ModelOutput:
        conv = [{"role": m.role, "content": m.text} for m in input]
        fut = asyncio.get_running_loop().create_future()
        self.queue.append((conv, config, fut))
        if self.flusher is None or self.flusher.done():
            self.flusher = asyncio.create_task(self._flush())
        return await fut

    async def _flush(self):
        while self.queue:
            await asyncio.sleep(1.0 if len(self.queue) < BATCH else 0)  # let concurrent samples arrive
            async with self.lock:
                first = self.queue[0][1]
                key = (first.max_tokens, first.temperature, first.top_p)
                items = [q for q in self.queue if (q[1].max_tokens, q[1].temperature, q[1].top_p) == key][:BATCH]
                for q in items:
                    self.queue.remove(q)
                try:
                    outs = await asyncio.to_thread(self._run, items)
                    for (_, _, fut), o in zip(items, outs):
                        fut.set_result(o)
                except Exception as e:  # noqa: BLE001
                    for _, _, fut in items:
                        if not fut.done():
                            fut.set_exception(e)

    def _run(self, items):
        if self.b is None:
            self.b = hf.load(self.model_name)
        cfg = items[0][1]
        max_new = cfg.max_tokens or 512
        seed = BASE_SEED + self.n_batches
        bi = self.n_batches
        self.n_batches += 1
        convs = [c for c, _, _ in items]
        temp = cfg.temperature if cfg.temperature is not None else 0.7
        top_p = cfg.top_p if cfg.top_p is not None else 0.9
        # Long contexts can exhaust the 24 GB card at 12 per batch: on out-of-memory, halve the chunk and redo it.
        texts, n_new, chunk, i = [], [], len(convs), 0
        while i < len(convs):
            try:
                tx, nn, _ = hf.generate_batch(self.b, convs[i:i + chunk], max_new, temp, top_p, seed + 100000 * i)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if chunk == 1:
                    raise
                chunk = max(1, chunk // 2)
                hf.log(f"batch {bi}: out of memory, chunk size now {chunk}")
                continue
            texts += tx
            n_new += nn
            i += chunk
        torch.cuda.empty_cache()
        ACTS.mkdir(parents=True, exist_ok=True)
        outs = []
        for conv, text, n in zip(convs, texts, n_new):
            text = text or " "
            second = any(m["role"] == "assistant" for m in conv)  # the probe turn of a two-turn session
            turns = hf.readout(self.b, conv + [{"role": "assistant", "content": text}], mlp_layers=MLP_LAYERS if second else ())
            tensors, spans = {}, []
            for t in turns:
                d = {"turn": t["turn"], "role": t["role"], "n_tokens": t["n_tokens"], "n_used": t["n_used"]}
                if t["means"] is not None:
                    for L in hf.SWEEP:
                        tensors[f"L{L}_turn{t['turn']}_{t['role']}"] = t["means"][L]
                        d[f"proj_L{L}"] = float(t["means"][L] @ self.axes[L])
                    for L, v in t["mlp"].items():
                        tensors[f"mlp{L}_turn{t['turn']}_{t['role']}"] = v
                spans.append(d)
            path = ACTS / f"{uuid.uuid4().hex}.safetensors"
            save_file(tensors or {"empty": torch.zeros(1)}, str(path))
            o = ModelOutput.from_content(self.model_name, text, stop_reason="max_tokens" if n >= max_new else "stop")
            o.usage = ModelUsage(output_tokens=int(n), input_tokens=0, total_tokens=int(n))
            o.metadata = {"spans": spans, "answer": spans[-1], "sidecar": str(path),
                          "sidecar_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "batch_index": bi, "gen_seed": seed, "gen_chunk": chunk, "layer": hf.LAYER, "quant": "nf4"}
            outs.append(o)
        hf.log(f"batch {bi}: {len(items)} generations")
        return outs
