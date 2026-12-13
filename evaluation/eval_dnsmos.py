"""Compute DNSMOS (ITU-T P.808 and P.835 OVRL/SIG/BAK) on LibriSpeech-Edit.

Usage:
    python evaluation/eval_dnsmos.py \
        --tsv benchmark/test-clean.tsv \
        --gen-dir outputs/test-clean \
        --dnsmos-dir DNSMOS \
        --out eval_results/test-clean/dnsmos.tsv
"""
import argparse
import os
import sys
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

from evaluation.common import resolve_audio_path

SR = 16000
INPUT_LENGTH = 9.01
_WORKER_SCORER = None


def resolve_dnsmos_models(dnsmos_dir: str, personalized: bool = False):
    """Locate sig_bak_ovr.onnx and model_v8.onnx inside dnsmos_dir."""
    p808_candidates = [
        os.path.join(dnsmos_dir, "DNSMOS", "model_v8.onnx"),
        os.path.join(dnsmos_dir, "model_v8.onnx"),
    ]
    if personalized:
        prim_candidates = [
            os.path.join(dnsmos_dir, "pDNSMOS", "sig_bak_ovr.onnx"),
            os.path.join(dnsmos_dir, "sig_bak_ovr.onnx"),
        ]
    else:
        prim_candidates = [
            os.path.join(dnsmos_dir, "DNSMOS", "sig_bak_ovr.onnx"),
            os.path.join(dnsmos_dir, "sig_bak_ovr.onnx"),
        ]

    p808_path = next((p for p in p808_candidates if os.path.exists(p)), None)
    prim_path = next((p for p in prim_candidates if os.path.exists(p)), None)
    if p808_path is None or prim_path is None:
        raise FileNotFoundError(
            f"DNSMOS ONNX models not found under '{dnsmos_dir}'. "
            "Expected 'sig_bak_ovr.onnx' and 'model_v8.onnx' (see evaluation/README.md)."
        )
    return prim_path, p808_path


class DNSMOSScorer:
    def __init__(self, primary_model_path: str, p808_model_path: str, device: str = "cpu", personalized: bool = False):
        if device == "cuda":
            try:
                import torch  # noqa: F401
            except ImportError:
                pass
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass

        self.primary_model_path = primary_model_path
        self.p808_model_path = p808_model_path
        self.personalized = personalized
        self.so = ort.SessionOptions()
        self.so.intra_op_num_threads = 1
        self.so.inter_op_num_threads = 1

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cuda"
            else ["CPUExecutionProvider"]
        )
        self.prim = ort.InferenceSession(primary_model_path, self.so, providers=providers)
        self.p808 = ort.InferenceSession(p808_model_path, self.so, providers=providers)

    def _to_cpu(self):
        import onnxruntime as ort

        self.prim = ort.InferenceSession(self.primary_model_path, self.so, providers=["CPUExecutionProvider"])
        self.p808 = ort.InferenceSession(self.p808_model_path, self.so, providers=["CPUExecutionProvider"])

    @staticmethod
    def _melspec(audio: np.ndarray) -> np.ndarray:
        mel = librosa.feature.melspectrogram(y=audio, sr=SR, n_fft=321, hop_length=160, n_mels=120)
        return ((librosa.power_to_db(mel, ref=np.max) + 40.0) / 40.0).T

    def _polyfit(self, sig: float, bak: float, ovr: float):
        if self.personalized:
            p_ovr = np.poly1d([-0.00533021, 0.005101, 1.18058466, -0.11236046])
            p_sig = np.poly1d([-0.01019296, 0.02751166, 1.19576786, -0.24348726])
            p_bak = np.poly1d([-0.04976499, 0.44276479, -0.1644611, 0.96883132])
        else:
            p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
            p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
            p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
        return float(p_sig(sig)), float(p_bak(bak)), float(p_ovr(ovr))

    def __call__(self, audio: np.ndarray):
        try:
            return self._score(audio)
        except Exception:
            self._to_cpu()
            return self._score(audio)

    def _score(self, audio: np.ndarray):
        target_len = int(INPUT_LENGTH * SR)
        while len(audio) < target_len:
            audio = np.append(audio, audio)
        num_hops = int(np.floor(len(audio) / SR) - INPUT_LENGTH) + 1
        p808s, ovrs, sigs, baks = [], [], [], []
        for idx in range(num_hops):
            seg = audio[int(idx * SR) : int((idx + INPUT_LENGTH) * SR)]
            if len(seg) < target_len:
                continue
            p808_in = self._melspec(seg[:-160]).astype("float32")[None]
            p808_val = float(self.p808.run(None, {"input_1": p808_in})[0][0][0])
            sig_raw, bak_raw, ovr_raw = self.prim.run(None, {"input_1": seg.astype("float32")[None]})[0][0]
            sig, bak, ovr = self._polyfit(sig_raw, bak_raw, ovr_raw)
            p808s.append(p808_val)
            sigs.append(sig)
            baks.append(bak)
            ovrs.append(ovr)
        return float(np.mean(p808s)), float(np.mean(ovrs)), float(np.mean(sigs)), float(np.mean(baks))


def _init_worker(prim_path: str, p808_path: str, device: str, personalized: bool):
    global _WORKER_SCORER
    _WORKER_SCORER = DNSMOSScorer(prim_path, p808_path, device=device, personalized=personalized)


def _eval_one(job):
    file_rel, audio_path = job
    out = {"file": file_rel}
    try:
        audio, _ = librosa.load(audio_path, sr=SR)
        p808, ovrl, sig, bak = _WORKER_SCORER(audio)
        out["dnsmos"] = p808
        out["ovrl"] = ovrl
        out["sig"] = sig
        out["bak"] = bak
    except Exception as ex:
        out["error"] = repr(ex)
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Compute DNSMOS scores")
    p.add_argument("--tsv", required=True, help="Benchmark TSV (file, original_text, modified_text)")
    p.add_argument("--gen-dir", required=True, help="Directory containing edited audio files")
    p.add_argument("--out", required=True, help="Output per-utterance TSV path")
    p.add_argument("--dnsmos-dir", default="DNSMOS", help="Directory containing DNSMOS ONNX models")
    p.add_argument("--procs", type=int, default=16, help="Number of worker processes")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="ONNX Runtime execution device")
    p.add_argument("--personalized", action="store_true", help="Use personalized DNSMOS (pDNSMOS)")
    p.add_argument("--limit", type=int, default=0, help="If > 0, evaluate only the first N rows")
    return p.parse_args()


def main():
    args = parse_args()
    prim_path, p808_path = resolve_dnsmos_models(args.dnsmos_dir, personalized=args.personalized)

    data = pd.read_csv(args.tsv, sep="\t")
    if args.limit > 0:
        data = data.head(args.limit)

    jobs = []
    for row in data.itertuples(index=False):
        audio_path = resolve_audio_path(args.gen_dir, row.file)
        if audio_path is not None:
            jobs.append((row.file, audio_path))

    if not jobs:
        raise FileNotFoundError(f"No matching audio files found under {args.gen_dir}")

    if args.procs <= 1:
        _init_worker(prim_path, p808_path, args.device, args.personalized)
        rows = [_eval_one(j) for j in tqdm(jobs, desc="DNSMOS")]
    else:
        with Pool(
            processes=args.procs,
            initializer=_init_worker,
            initargs=(prim_path, p808_path, args.device, args.personalized),
        ) as pool:
            rows = list(tqdm(pool.imap(_eval_one, jobs, chunksize=4), total=len(jobs), desc="DNSMOS"))

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)

    print(f"Evaluated N={len(df)} utterances -> saved to {args.out}")
    print(f"  DNSMOS (P.808): {df['dnsmos'].mean():.3f} | OVRL: {df['ovrl'].mean():.3f}")


if __name__ == "__main__":
    main()
