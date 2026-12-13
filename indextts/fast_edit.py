"""Optimized AST speech editing backend (IndexTTS-2 + AWFG).

Key optimizations over the baseline pipeline (same algorithm, beam-3, 25 Euler steps):
  * Eliminates redundant AR sampling in the source inversion branch;
  * Computes source w2v-BERT semantic codes and source mel once instead of three times;
  * Runs Qwen3 forced alignment directly on in-memory int16-quantized waveforms (no temp wav I/O);
  * DiT estimator: per-shape CUDA-graph replay (optional 2-GPU CFG split via SplitCFGEstimator);
  * GPT decoding step: CUDA-graph replay with a static KV cache inside HF beam search, single
    host transfer per beam step, and prefix-only KV cache reordering;
  * Optional second GPU worker process (SourceWorker) to overlap the source inversion branch with
    target AR generation.
"""
import contextlib
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

SR = 22050
_LANG_MAP = {"en": "English", "zh": "Chinese"}


def sync():
    torch.cuda.synchronize()


def load_lite(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", language="en"):
    """IndexTTS2_Edit without WhisperX / QwenEmotion (unused when the source transcript is given)."""
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(model_dir, "hf_cache"))
    import whisperx
    whisperx.load_model = lambda *a, **k: None
    import indextts.infer_v2_edit as ie
    ie.QwenEmotion = lambda *a, **k: None
    return ie.IndexTTS2_Edit(cfg_path=cfg_path, model_dir=model_dir, language=language,
                             use_fp16=False, use_cuda_kernel=False, use_deepspeed=False)


# ----------------------------------------------------------------------------------------------
# CUDA-graph DiT estimator
# ----------------------------------------------------------------------------------------------
class GraphEstimator(torch.nn.Module):
    """Drop-in replacement for cfm.estimator that replays a CUDA graph captured per exact input shape
    (bit-identical to eager). Padding lengths to reusable buckets is not exact here: the WaveNet
    head's SConv1d layers pad in reflect mode, so frames at the true end would see different values."""

    def __init__(self, est, max_graphs=4):
        super().__init__()
        self.est = est
        self.max_graphs = max_graphs
        self.cache = OrderedDict()
        self.n_captures = 0
        self.pool = None
        self.stream = None

    @contextlib.contextmanager
    def _static_mask(self, T):
        # DiT calls sequence_mask(x_lens) whose length.max() forces a host sync; give it the length
        import indextts.s2mel.modules.diffusion_transformer as dtm
        orig = dtm.sequence_mask
        dtm.sequence_mask = lambda length, max_length=None: orig(length, T if max_length is None else max_length)
        try:
            yield
        finally:
            dtm.sequence_mask = orig

    def _capture(self, args):
        dev = args[0].device
        T = args[0].shape[-1] + int(self.est.style_as_token) + int(self.est.time_as_token)
        assert int(args[2].max()) + int(self.est.style_as_token) + int(self.est.time_as_token) == T
        ins = [a.clone() for a in args]
        cur = torch.cuda.current_stream(dev)
        first = self.stream is None
        if first:
            self.stream = torch.cuda.Stream(device=dev)
            self.pool = torch.cuda.graph_pool_handle()
        self.stream.wait_stream(cur)
        with self._static_mask(T), torch.cuda.stream(self.stream):
            if first:
                self.est(*ins)  # warm-up (lazy cuBLAS/cuDNN state for this stream)
            g = torch.cuda.CUDAGraph()
            # low-level capture: torch.cuda.graph() would also run synchronize/gc.collect/empty_cache
            g.capture_begin(pool=self.pool)
            out = self.est(*ins)
            g.capture_end()
        cur.wait_stream(self.stream)
        self.n_captures += 1
        return g, ins, out

    def forward(self, x, prompt_x, x_lens, t, style, cond):
        args = (x, prompt_x, x_lens, t, style, cond)
        key = tuple((tuple(a.shape), a.dtype) for a in args)
        ent = self.cache.pop(key, None)
        if ent is None:
            ent = self._capture(args)
            while len(self.cache) >= self.max_graphs:
                self.cache.popitem(last=False)
        self.cache[key] = ent
        g, ins, out = ent
        for s, a in zip(ins, args):
            s.copy_(a)
        g.replay()
        return out.clone()


def move_tensor_attrs(model, dev):
    """.to() moves parameters and buffers only; the DiT also keeps plain tensor attributes."""
    for m in model.modules():
        for k, v in list(vars(m).items()):
            if isinstance(v, torch.Tensor) and not isinstance(v, torch.nn.Parameter) and k not in m._buffers:
                setattr(m, k, v.to(dev))


class SplitCFGEstimator(torch.nn.Module):
    """Stacked CFG pair (batch 2): conditional half on the main GPU, unconditional half on a second
    GPU, both CUDA graphs, running concurrently; batch-1 calls (inversion) stay on the main GPU.
    The unconditional half's prompt/style/content inputs are zeros by construction (checked once per
    shape), so only x and t cross GPUs each step. Same arithmetic as the batch-2 forward (layers act
    per item), up to GEMM tiling / summation order."""

    def __init__(self, est, dev2, max_graphs=4):
        super().__init__()
        import copy
        self.dev0 = next(est.parameters()).device
        self.dev2 = torch.device(dev2)
        strip_weight_norm(est)
        est2 = copy.deepcopy(est).to(self.dev2)
        move_tensor_attrs(est2, self.dev2)
        self.g0 = GraphEstimator(est, max_graphs)
        self.g1 = GraphEstimator(est2, max_graphs)
        self.s1 = torch.cuda.Stream(device=self.dev2)
        self.zeros = OrderedDict()

    def _zeros(self, args):
        key = tuple(tuple(a.shape) for a in args)
        z = self.zeros.get(key)
        if z is None:
            assert all(not bool(args[i][1].any()) for i in (1, 4, 5)), "unconditional half must be zeros"
            z = self.zeros[key] = [torch.zeros_like(args[i][1:2], device=self.dev2) for i in (1, 4, 5)]
            while len(self.zeros) > 4:
                self.zeros.popitem(last=False)
        return z

    def forward(self, x, prompt_x, x_lens, t, style, cond):
        if x.shape[0] != 2:
            return self.g0(x, prompt_x, x_lens, t, style, cond)
        args = (x, prompt_x, x_lens, t, style, cond)
        zp, zs, zc = self._zeros(args)
        with torch.cuda.device(self.dev2), torch.cuda.stream(self.s1):
            # cross-GPU copies run on the source GPU after a two-way stream barrier; s1 waits for them
            x1, l1, t1 = (a.to(self.dev2, non_blocking=True) for a in (x[1:2], x_lens, t[1:2]))
            out1 = self.g1(x1, zp, l1, t1, zs, zc)
        out0 = self.g0(x[0:1], prompt_x[0:1], x_lens, t[0:1], style[0:1], cond[0:1])
        with torch.cuda.device(self.dev2), torch.cuda.stream(self.s1):
            out1 = out1.to(self.dev0, non_blocking=True)  # after g1 on s1; also waits for g0's stream
        return torch.cat([out0, out1], 0)


def strip_weight_norm(model):
    """Fold weight-norm hooks into plain weights (same g*v/|v| the hook computes every forward)."""
    from torch.nn.utils.weight_norm import WeightNorm
    n = 0
    for m in model.modules():
        for hook in list(m._forward_pre_hooks.values()):
            if isinstance(hook, WeightNorm):
                torch.nn.utils.remove_weight_norm(m, hook.name)
                n += 1
    return n


def install_graph_dit(tts, split_dev=None):
    """CUDA-graph DiT (exact shapes); split_dev: run the CFG pair's unconditional half on that GPU."""
    cfm = tts.s2mel.models["cfm"]
    est = cfm.estimator
    if isinstance(est, (GraphEstimator, SplitCFGEstimator)):
        return est
    strip_weight_norm(est)
    cfm.estimator = SplitCFGEstimator(est, split_dev) if split_dev is not None else GraphEstimator(est)
    return cfm.estimator


# ----------------------------------------------------------------------------------------------
# CUDA-graph GPT decoding step (static KV cache) inside HF beam search
# ----------------------------------------------------------------------------------------------
class FastGPTDecode:
    """Replaces GPT2InferenceModel.forward for single-token steps of a `beams`-wide search.

    The prompt (prefill) runs eagerly through the original forward; its KV cache is copied into a
    static buffer. Each decoding step then replays a CUDA graph (one per 256-token bucket of the
    attended length) that embeds the new tokens, writes their K/V at the current position and
    attends over the bucket with an additive mask. HF keeps doing logits processing, sampling and
    beam bookkeeping. Beam reordering copies, for each row replaced by another beam, only the
    positions after the two rows' longest common prefix (K/V at a position depend only on the
    tokens up to it; pairwise prefix lengths are tracked on the host from the beam bookkeeping).
    """

    def __init__(self, im, beams=3, smax=3072, bucket=256, attn="eager"):
        self.im = im
        self.attn = attn  # "eager": GPT2Attention._attn arithmetic (matmul/scale/mask/softmax/matmul); "sdpa"
        g = im.transformer
        p = next(g.parameters())
        self.dev, self.dt = p.device, p.dtype
        self.L, self.H = len(g.h), g.h[0].attn.num_heads
        self.D = g.h[0].attn.embed_dim
        self.Dh = self.D // self.H
        self.B, self.smax, self.bucket = beams, smax, bucket
        a0 = g.h[0].attn
        assert not getattr(a0, "scale_attn_by_inverse_layer_idx", False) and not getattr(a0, "reorder_and_upcast_attn", False)
        shape = (self.L, beams, self.H, smax, self.Dh)
        self.K = torch.zeros(shape, device=self.dev, dtype=self.dt)
        self.V = torch.zeros(shape, device=self.dev, dtype=self.dt)
        self.tok = torch.zeros(beams, 1, dtype=torch.long, device=self.dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.cur = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.ar = torch.arange(smax, device=self.dev)
        self.scale = torch.full([], self.Dh ** 0.5, dtype=self.dt, device=self.dev)
        self.neg = torch.full([], torch.finfo(self.dt).min, dtype=self.dt, device=self.dev)
        self.graphs = {}
        self.n_valid = 0
        self.lcp = None  # pairwise common-prefix lengths of the cache rows (host), None = unknown
        self.fed = None  # host copy of the tokens fed at the next step
        self.n_copied = 0
        self.orig_forward = im.forward
        self.dummy = ((torch.zeros(1),),)  # truthy legacy-format placeholder for HF's cache plumbing

    def _step(self, S):
        im, g = self.im, self.im.transformer
        B, H, Dh, D = self.B, self.H, self.Dh, self.D
        x = im.embeddings(self.tok) + im.text_pos_embedding.emb(self.pos).unsqueeze(0)
        valid = (self.ar[:S] <= self.cur).view(1, 1, 1, S)
        mask = torch.zeros(1, 1, 1, S, device=self.dev, dtype=self.dt).masked_fill(~valid, float("-inf"))
        for l, blk in enumerate(g.h):
            q, k, v = blk.attn.c_attn(blk.ln_1(x)).split(D, dim=2)
            q = q.view(B, 1, H, Dh).transpose(1, 2)
            self.K[l].index_copy_(2, self.cur, k.view(B, 1, H, Dh).transpose(1, 2))
            self.V[l].index_copy_(2, self.cur, v.view(B, 1, H, Dh).transpose(1, 2))
            Kl, Vl = self.K[l, :, :, :S], self.V[l, :, :, :S]
            if self.attn == "eager":  # same ops as GPT2Attention._attn; masked keys get weight exactly 0
                w = torch.matmul(q, Kl.transpose(-1, -2)) / self.scale
                w = torch.softmax(torch.where(valid, w, self.neg), dim=-1).type(Vl.dtype)
                a = torch.matmul(w, Vl)
            else:
                a = F.scaled_dot_product_attention(q, Kl, Vl, attn_mask=mask)
            x = x + blk.attn.c_proj(a.transpose(1, 2).reshape(B, 1, D))
            x = x + blk.mlp(blk.ln_2(x))
        return im.lm_head(g.ln_f(x))

    def _capture(self, S):
        cur = torch.cuda.current_stream()
        s = torch.cuda.Stream()
        s.wait_stream(cur)
        with torch.cuda.stream(s):
            self._step(S)  # warm-up writes the same K/V the replay writes
            g = torch.cuda.CUDAGraph()
            g.capture_begin()
            out = self._step(S)
            g.capture_end()
        cur.wait_stream(s)
        return g, out

    def forward(self, input_ids=None, past_key_values=None, attention_mask=None, token_type_ids=None,
                position_ids=None, head_mask=None, inputs_embeds=None, encoder_hidden_states=None,
                encoder_attention_mask=None, labels=None, use_cache=None, output_attentions=None,
                output_hidden_states=None, return_dict=None):
        from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions
        if input_ids.shape[1] != 1 or input_ids.shape[0] != self.B:
            out = self.orig_forward(input_ids=input_ids, past_key_values=None, attention_mask=attention_mask,
                                    token_type_ids=token_type_ids, position_ids=position_ids, use_cache=True,
                                    return_dict=True)
            assert input_ids.shape[0] == self.B and bool(attention_mask.all())
            S0 = out.past_key_values[0][0].shape[2]
            assert S0 < self.smax
            for l, (k, v) in enumerate(out.past_key_values):
                self.K[l, :, :, :S0].copy_(k)
                self.V[l, :, :, :S0].copy_(v)
            self.n_valid = S0
            self.lcp = [[S0] * self.B for _ in range(self.B)]  # identical prompt rows
            self.fed = None
            _BEAM_HOST.clear()
            out.past_key_values = self.dummy
            return out
        n = attention_mask.shape[1]  # sequence length including the new token
        assert n - 1 == self.n_valid and n <= self.smax, (n, self.n_valid)
        self.tok.copy_(input_ids)
        self.pos.fill_(n - self.im.cached_mel_emb.shape[1])
        self.cur.fill_(n - 1)
        S = min(self.smax, -(-n // self.bucket) * self.bucket)
        ent = self.graphs.get(S)
        if ent is None:
            ent = self.graphs[S] = self._capture(S)
        ent[0].replay()
        fed = _BEAM_HOST.get("tokens") if _BEAM_HOST.get("step") == n else None
        if self.lcp is not None and fed is not None:
            c = n - 1  # rows with equal prefixes stay equal if they were fed the same token
            self.lcp = [[c + 1 if self.lcp[a][b] == c and fed[a] == fed[b] else self.lcp[a][b]
                         for b in range(self.B)] for a in range(self.B)]
        else:
            self.lcp = None
        self.n_valid = n
        return CausalLMOutputWithCrossAttentions(logits=ent[1].clone(), past_key_values=self.dummy)

    def reorder(self, past, beam_idx):
        n = self.n_valid
        par = _BEAM_HOST.get("parents") if _BEAM_HOST.get("step") == n + 1 else None
        if self.lcp is None or par is None:
            self.K[:, :, :, :n] = self.K[:, beam_idx, :, :n]
            self.V[:, :, :, :n] = self.V[:, beam_idx, :, :n]
            self.lcp = None
            return past
        moves = [(i, par[i], self.lcp[i][par[i]]) for i in range(self.B) if par[i] != i and self.lcp[i][par[i]] < n]
        if moves:
            src = [(self.K[:, j, :, s:n].clone(), self.V[:, j, :, s:n].clone()) for i, j, s in moves]
            for (i, j, s), (k, v) in zip(moves, src):
                self.K[:, i, :, s:n].copy_(k)
                self.V[:, i, :, s:n].copy_(v)
                self.n_copied += n - s
        self.lcp = [[n if par[i] == par[j] else self.lcp[par[i]][par[j]] for j in range(self.B)] for i in range(self.B)]
        return past


_BEAM_HOST = {}  # host copy of the last beam decision, shared with FastGPTDecode


def _fast_beam_process(self, input_ids, next_scores, next_tokens, next_indices, pad_token_id=None,
                       eos_token_id=None, beam_indices=None, group_index=0, decoder_prompt_len=0):
    """BeamSearchScorer.process with the same decisions, but one host transfer per step instead of
    per-candidate CUDA element ops and .item() syncs (float32 scores round-trip exactly)."""
    from collections import UserDict
    cur_len = input_ids.shape[-1] + 1
    batch_size = len(self._beam_hyps) // self.num_beam_groups
    G = self.group_size
    if batch_size != (input_ids.shape[0] // G):
        raise ValueError(f"A beam size of {input_ids.shape[0]} is used as the input, but a beam size of {G} is expected")
    device = input_ids.device
    packed = torch.stack([next_scores.float(), next_tokens.to(next_scores.dtype), next_indices.to(next_scores.dtype)])
    ns, nt, ni = packed.cpu().tolist()  # token ids < 2^24, exact in float32
    nt = [[int(v) for v in row] for row in nt]
    ni = [[int(v) for v in row] for row in ni]
    if eos_token_id is None:
        eos = set()
    elif isinstance(eos_token_id, torch.Tensor):
        eos = set(eos_token_id.view(-1).tolist())
    else:
        eos = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id)
    out_s = [[0.0] * G for _ in range(batch_size)]
    out_t = [[0] * G for _ in range(batch_size)]
    out_i = [[0] * G for _ in range(batch_size)]
    for b in range(batch_size):
        bgi = b * self.num_beam_groups + group_index
        if self._done[bgi]:
            if self.num_beams < len(self._beam_hyps[bgi]):
                raise ValueError(f"Batch can only be done if at least {self.num_beams} beams have been generated")
            if eos_token_id is None or pad_token_id is None:
                raise ValueError("Generated beams >= num_beams -> eos_token_id and pad_token have to be defined")
            out_t[b] = [int(pad_token_id)] * G
            continue
        beam_idx = 0
        for rank, (tok, sc, idx) in enumerate(zip(nt[b], ns[b], ni[b])):
            bbi = b * G + idx
            if eos and tok in eos:
                if rank >= G:
                    continue
                beam_index = beam_indices[bbi] + (bbi,) if beam_indices is not None else None
                self._beam_hyps[bgi].add(input_ids[bbi].clone(), sc, beam_indices=beam_index,
                                         generated_len=cur_len - decoder_prompt_len)
            else:
                out_s[b][beam_idx], out_t[b][beam_idx], out_i[b][beam_idx] = sc, tok, bbi
                beam_idx += 1
            if beam_idx == G:
                break
        if beam_idx < G:
            raise ValueError(f"At most {G} tokens in {nt[b]} can be equal to `eos_token_id: {eos}`.")
        self._done[bgi] = self._done[bgi] or self._beam_hyps[bgi].is_done(max(ns[b]), cur_len, decoder_prompt_len)
    _BEAM_HOST.update(step=cur_len, tokens=[t for row in out_t for t in row], parents=[i for row in out_i for i in row])
    return UserDict({
        "next_beam_scores": torch.tensor(out_s, dtype=next_scores.dtype).view(-1).to(device),
        "next_beam_tokens": torch.tensor(out_t, dtype=next_tokens.dtype).view(-1).to(device),
        "next_beam_indices": torch.tensor(out_i, dtype=next_indices.dtype).view(-1).to(device),
    })


def _cached_processor_call(self, input_ids, scores, **kwargs):
    """LogitsProcessorList.__call__ without re-running inspect.signature on every step."""
    import inspect
    cache = _cached_processor_call.__dict__.setdefault("sig", {})
    for processor in self:
        n = cache.get(type(processor))
        if n is None:
            n = cache[type(processor)] = len(inspect.signature(processor.__call__).parameters)
        if n > 2:
            scores = processor(input_ids, scores, **kwargs)
        else:
            scores = processor(input_ids, scores)
    return scores


def install_fast_gpt(tts, fast_beam=True, **kw):
    im = tts.gpt.inference_model
    dec = FastGPTDecode(im, **kw)
    im.forward = dec.forward
    im._reorder_cache = dec.reorder
    if fast_beam:
        from transformers.generation import beam_search, logits_process
        beam_search.BeamSearchScorer._orig_process = beam_search.BeamSearchScorer.process
        beam_search.BeamSearchScorer.process = _fast_beam_process
        logits_process.LogitsProcessorList._orig_call = logits_process.LogitsProcessorList.__call__
        logits_process.LogitsProcessorList.__call__ = _cached_processor_call
    return dec


def uninstall_fast_gpt(tts, dec):
    im = tts.gpt.inference_model
    del im.forward
    del im._reorder_cache
    del dec


# ----------------------------------------------------------------------------------------------
# AST pipeline
# ----------------------------------------------------------------------------------------------
class FastAST:
    GEN = dict(do_sample=True, top_p=0.8, top_k=30, temperature=0.8, num_return_sequences=1,
               length_penalty=0.0, num_beams=3, repetition_penalty=10.0, max_generate_length=15000)

    def __init__(self, tts):
        self.tts = tts
        self.cfm = tts.s2mel.models["cfm"]
        self.FR = tts.bigvgan.h.sampling_rate / tts.mel_fn_args["hop_size"]

    def _tokens(self, text):
        t = self.tts
        segs = t.tokenizer.split_segments(t.tokenizer.tokenize(text), 800, quick_streaming_tokens=0)
        assert len(segs) == 1, "multi-segment texts are not supported by the AST pipeline"
        return torch.tensor(t.tokenizer.convert_tokens_to_ids(segs[0]), dtype=torch.int32, device=t.device).unsqueeze(0)

    def _len(self, x):
        return torch.tensor([x.shape[-1]], device=self.tts.device)

    @torch.inference_mode()
    def front(self, src):
        """Speaker/emotion features, prompt mel, style, prompt condition (as infer_generator)."""
        t = self.tts
        audio, sr = t._load_and_cut_audio(src, 15, False)
        audio_22k = torchaudio.transforms.Resample(sr, 22050)(audio)
        audio_16k = torchaudio.transforms.Resample(sr, 16000)(audio)
        inp = t.extract_features(audio_16k, sampling_rate=16000, return_tensors="pt")
        spk = t.get_emb(inp["input_features"].to(t.device), inp["attention_mask"].to(t.device))
        codes_src, S_ref = t.semantic_codec.quantize(spk)
        ref_mel = t.mel_fn(audio_22k.to(spk.device).float())
        feat = torchaudio.compliance.kaldi.fbank(audio_16k.to(ref_mel.device), num_mel_bins=80, dither=0, sample_frequency=16000)
        style = t.campplus_model((feat - feat.mean(dim=0, keepdim=True)).unsqueeze(0))
        prompt_condition = t.s2mel.models["length_regulator"](
            S_ref, ylens=torch.LongTensor([ref_mel.size(2)]).to(ref_mel.device), n_quantizers=3, f0=None)[0]
        emo_audio, _ = t._load_and_cut_audio(src, 15, False, sr=16000)
        einp = t.extract_features(emo_audio, sampling_rate=16000, return_tensors="pt")
        emo = t.get_emb(einp["input_features"].to(t.device), einp["attention_mask"].to(t.device))
        return dict(spk=spk, emo=emo, codes_src=codes_src, ref_mel=ref_mel, style=style, prompt_condition=prompt_condition)

    @staticmethod
    def source_mel(tts, src):
        """Full-length source mel, computed on CPU exactly as infer_recover / recomposition do."""
        waveform, sample_rate = torchaudio.load(src)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        return tts.mel_fn(torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=SR)(waveform))

    @torch.inference_mode()
    def target(self, fe, text, emo_alpha=0.9):
        """IndexTTS-2 synthesis of the target text (this alone is the TTS baseline)."""
        t = self.tts
        spk, emo = fe["spk"], fe["emo"]
        tt = self._tokens(text)
        emovec = t.gpt.merge_emovec(spk, emo, self._len(spk), self._len(emo), alpha=emo_alpha)
        codes, scl = t.gpt.inference_speech(spk, tt, emo, cond_lengths=self._len(spk), emo_cond_lengths=self._len(emo),
                                            emo_vec=emovec, **self.GEN)
        code_len = None
        for code in codes:
            if t.stop_mel_token not in code:
                code_len = len(code)
            else:
                code_len = (code == t.stop_mel_token).nonzero(as_tuple=False)[0] + 1 - 1
        codes = codes[:, :code_len]
        code_lens = torch.LongTensor([int(code_len)]).to(t.device)
        use_speed = torch.zeros(spk.size(0)).to(t.device).long()
        latent = t.gpt(scl, tt, self._len(tt), codes, self._len(codes), emo, cond_mel_lengths=self._len(spk),
                       emo_cond_mel_lengths=self._len(emo), emo_vec=emovec, use_speed=use_speed)
        latent = t.s2mel.models["gpt_layer"](latent)
        S_infer = t.semantic_codec.quantizer.vq2emb(codes.unsqueeze(1)).transpose(1, 2) + latent
        cond = t.s2mel.models["length_regulator"](S_infer, ylens=(code_lens * 1.72).long(), n_quantizers=3, f0=None)[0]
        cat_condition = torch.cat([fe["prompt_condition"], cond], dim=1)
        vc_target = self.cfm.inference(cat_condition, torch.LongTensor([cat_condition.size(1)]).to(cond.device),
                                       fe["ref_mel"], fe["style"], None, 25, inference_cfg_rate=0.5)
        m_tgt = vc_target[:, :, fe["ref_mel"].size(-1):]
        wav_tgt = torch.clamp(32767 * t.bigvgan(m_tgt.float()).squeeze().unsqueeze(0), -32767.0, 32767.0).cpu()
        return dict(m_tgt=m_tgt, cond=cond, wav_tgt=wav_tgt)

    @torch.inference_mode()
    def source(self, fe, ori_text, ori_mel):
        """Inversion branch of infer_recover without its discarded AR sampling."""
        t = self.tts
        spk, emo = fe["spk"], fe["emo"]
        tt = self._tokens(ori_text)
        emovec = t.gpt.merge_emovec(spk, emo, self._len(spk), self._len(emo), alpha=1.0)
        _, scl = t.gpt.inference_speech(spk, tt, emo, cond_lengths=self._len(spk), emo_cond_lengths=self._len(emo),
                                        only_speech_conditioning_latent=True)
        codes = fe["codes_src"]
        use_speed = torch.zeros(spk.size(0)).to(spk.device).long()
        latent = t.gpt(scl, tt, self._len(tt), codes, self._len(codes), emo, cond_mel_lengths=self._len(spk),
                       emo_cond_mel_lengths=self._len(emo), emo_vec=emovec, use_speed=use_speed)
        x1 = ori_mel.to(latent.device)
        latent = t.s2mel.models["gpt_layer"](latent)
        S_infer = t.semantic_codec.quantizer.vq2emb(codes.unsqueeze(1)).transpose(1, 2) + latent
        cond = t.s2mel.models["length_regulator"](S_infer, ylens=torch.tensor([x1.size(2)], device=codes.device).long(),
                                                  n_quantizers=3, f0=None)[0]
        cat_condition = torch.cat([fe["prompt_condition"], cond], dim=1)
        P = fe["ref_mel"].size(-1)
        x = torch.cat([torch.zeros((1, 80, P), device=x1.device, dtype=x1.dtype), x1], dim=-1)
        trace = self.cfm.solve_euler(x, torch.LongTensor([cat_condition.size(1)]).to(cond.device), fe["ref_mel"],
                                     cat_condition, fe["style"], None, torch.linspace(1, 0, 26, device=cat_condition.device),
                                     inference_cfg_rate=0)
        wav = torch.clamp(32767 * t.bigvgan(x1.float()).squeeze().unsqueeze(0), -32767.0, 32767.0)
        return dict(rev_cond=cond, trace=trace, ori_voc=wav.cpu().numpy()[0])

    def align(self, ori_voc, wav_tgt, ori_text, text):
        """Qwen3 forced alignment on the int16-quantised waveforms (what saving to wav and reloading gives)."""
        arr = lambda w: (w.type(torch.int16)[0].numpy().astype(np.float32) / 32768.0, SR)
        lang = _LANG_MAP.get(getattr(self.tts, "language", "en"), "English")
        return self.tts.QFA.align(audio=[arr(torch.from_numpy(ori_voc).unsqueeze(0)), arr(wav_tgt)],
                                  language=lang, text=[ori_text, text])

    @torch.inference_mode()
    def recompose(self, fe, tg, sb, ori_al, tgt_al, ori_mel):
        from indextts.infer_v2_edit import lcs
        FR = self.FR
        trace, rev_cond, m_tgt, cond = sb["trace"], sb["rev_cond"], tg["m_tgt"], tg["cond"]
        P = fe["ref_mel"].size(-1)
        rev_z = trace[-1][..., P:]
        T_ori = rev_z.shape[2]
        ori_words = [i.text for i in ori_al]
        ori_starts = [i.start_time for i in ori_al]
        ori_starts[0] = 0
        ori_starts.append(T_ori / FR)
        tgt_words = [i.text for i in tgt_al]
        tgt_starts = [i.start_time for i in tgt_al]
        tgt_starts[0] = 0
        tgt_starts.append(cond.shape[1] / FR)
        _, ori_idx, tgt_idx = lcs(ori_words, tgt_words)
        ori_mel = ori_mel.to(m_tgt.device)
        z_parts, trace_parts, fact, conds, matched = [], [], [], [], []
        ptr = 0
        for i in range(len(tgt_words)):
            if ptr < len(tgt_idx) and i == tgt_idx[ptr]:
                oi = ori_idx[ptr]
                s = ori_starts[oi]
                e = ori_starts[oi + 1] if oi + 1 < len(ori_starts) else T_ori / FR
                s = max(0, round(s * FR)); e = max(s, min(T_ori, round(e * FR)))
                z_parts.append(rev_z[..., s:e])
                trace_parts.append(trace[..., P + s : P + e])
                fact.append(ori_mel[..., s:e])
                conds.append(rev_cond[:, s:e, :])
                matched.append(torch.ones(e - s, dtype=torch.bool))
                ptr += 1
            else:
                s = tgt_starts[i]
                e = tgt_starts[i + 1] if i + 1 < len(tgt_starts) else m_tgt.shape[2] / FR
                s = max(0, round(s * FR)); e = max(s, min(m_tgt.shape[2], round(e * FR)))
                z_parts.append(torch.randn_like(m_tgt[..., s:e]))
                trace_parts.append(torch.zeros((*trace.shape[:-1], e - s), dtype=trace.dtype, device=trace.device))
                fact.append(m_tgt[..., s:e])
                conds.append(cond[:, s:e, :])
                matched.append(torch.zeros(e - s, dtype=torch.bool))
        ref_mel = fe["ref_mel"]
        x0 = torch.cat([ref_mel, torch.cat(z_parts, dim=-1)], dim=-1)
        m_fact = torch.cat(fact, dim=-1)
        mu_fact = torch.cat([fe["prompt_condition"], torch.cat(conds, dim=1)], dim=1)
        zeros_p = torch.zeros((*trace.shape[:-1], P), dtype=trace.dtype, device=trace.device)
        trace_recomp = torch.cat([zeros_p, torch.cat(trace_parts, dim=-1)], dim=-1)
        guide = torch.cat([torch.zeros_like(ref_mel), m_fact], dim=-1)
        matched_full = torch.cat([torch.zeros(P, dtype=torch.bool), torch.cat(matched)]).to(x0.device)
        return dict(x0=x0, mu_fact=mu_fact, trace=trace_recomp, guide=guide, matched=matched_full, P=P)

    @torch.inference_mode()
    def solve(self, fe, st, lam=0.8, cfg_rate=0.5):
        """Guided Euler solve implementing AWFG (Eq. 8–10) and vocoding."""
        x, mu, P = st["x0"].clone(), st["mu_fact"].clone(), st["P"]
        ref_mel, style, guide, trace_recomp = fe["ref_mel"], fe["style"], st["guide"], st["trace"]
        matched = st["matched"].view(1, 1, -1).to(x.dtype)
        t_span = torch.linspace(0, 1, 26, device=x.device)
        x_lens = torch.LongTensor([mu.size(1)]).to(x.device)
        est = self.cfm.estimator
        t = t_span[0]
        prompt_x = torch.zeros_like(x)
        prompt_x[..., :P] = ref_mel[..., :P]
        x[..., :P] = 0
        zeros_px, zeros_style, zeros_mu = torch.zeros_like(prompt_x), torch.zeros_like(style), torch.zeros_like(mu)
        px2, st2, mu2 = torch.cat([prompt_x, zeros_px], 0), torch.cat([style, zeros_style], 0), torch.cat([mu, zeros_mu], 0)
        for step in range(1, len(t_span)):
            dt = t_span[step] - t_span[step - 1]
            out = est(torch.cat([x, x], 0), px2, x_lens, torch.cat([t.unsqueeze(0), t.unsqueeze(0)], 0), st2, mu2)
            v, v_null = out.chunk(2, dim=0)
            v = (1.0 + cfg_rate) * v - cfg_rate * v_null
            d = torch.square(trace_recomp[-step] - x).mean(-2, keepdim=True)
            gamma = lam * (1.0 - torch.exp(-d)) * matched
            v = (1.0 - gamma) * v + gamma * (guide - x) / (t_span[-1] - t_span[step - 1])
            x = x + dt * v
            t = t + dt
            x[:, :, :P] = 0
        mel = x[:, :, P:]
        return torch.clamp(32767 * self.tts.bigvgan(mel.float()).squeeze().unsqueeze(0), -32767.0, 32767.0).cpu()

    # ------------------------------------------------------------------------------------------
    def edit(self, src, text, ori_text, lam=0.8, cfg_rate=0.5, worker=None, timing=None):
        """Full AST edit. With `worker`, the source branch runs concurrently in another process/GPU."""
        tm = timing if timing is not None else {}
        sync(); t0 = time.perf_counter()
        if worker is not None:
            worker.submit(src, ori_text)
        fe = self.front(src)
        ori_mel = self.source_mel(self.tts, src)
        sync(); tm["front"] = time.perf_counter() - t0
        tg = self.target(fe, text)
        sync(); tm["target"] = time.perf_counter() - t0
        if worker is not None:
            sb = worker.result(self.tts.device)
        else:
            sb = self.source(fe, ori_text, ori_mel)
        sync(); tm["source_ready"] = time.perf_counter() - t0
        ori_al, tgt_al = self.align(sb["ori_voc"], tg["wav_tgt"], ori_text, text)
        st = self.recompose(fe, tg, sb, ori_al, tgt_al, ori_mel)
        sync(); tm["recomposed"] = time.perf_counter() - t0
        wav = self.solve(fe, st, lam=lam, cfg_rate=cfg_rate)
        sync(); tm["total"] = time.perf_counter() - t0
        return wav, tg["wav_tgt"]

    def tts_only(self, src, text, timing=None):
        tm = timing if timing is not None else {}
        sync(); t0 = time.perf_counter()
        fe = self.front(src)
        tg = self.target(fe, text)
        sync(); tm["total"] = time.perf_counter() - t0
        return tg["wav_tgt"]


# ----------------------------------------------------------------------------------------------
# Source-branch worker process (second GPU)
# ----------------------------------------------------------------------------------------------
def _worker_main(gpu, graph_dit, cfg_path, model_dir, language, req, res):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    sys.path.insert(0, os.getcwd())
    tts = load_lite(cfg_path=cfg_path, model_dir=model_dir, language=language)
    if graph_dit:
        install_graph_dit(tts)
    fa = FastAST(tts)
    res.put("ready")
    while True:
        item = req.get()
        if item is None:
            break
        src, ori_text = item
        fe = fa.front(src)
        sb = fa.source(fe, ori_text, fa.source_mel(tts, src))
        res.put({"rev_cond": sb["rev_cond"].cpu(), "trace": sb["trace"].cpu(), "ori_voc": sb["ori_voc"]})


class SourceWorker:
    def __init__(self, gpu, graph_dit=True, cfg_path="checkpoints/config.yaml", model_dir="checkpoints", language="en"):
        """gpu: index among this process's visible devices."""
        import torch.multiprocessing as mp
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        phys = vis.split(",")[gpu] if vis else str(gpu)
        ctx = mp.get_context("spawn")
        self.req, self.res = ctx.Queue(), ctx.Queue()
        self.p = ctx.Process(
            target=_worker_main,
            args=(phys, graph_dit, cfg_path, model_dir, language, self.req, self.res),
            daemon=True,
        )
        self.p.start()
        assert self.res.get() == "ready"

    def submit(self, src, ori_text):
        self.req.put((src, ori_text))

    def result(self, device):
        r = self.res.get()
        return {"rev_cond": r["rev_cond"].to(device, non_blocking=True), "trace": r["trace"].to(device, non_blocking=True),
                "ori_voc": r["ori_voc"]}

    def close(self):
        self.req.put(None)
        self.p.join(timeout=30)
