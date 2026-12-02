"""
run.py -- run Qwen2-VL-7B-Instruct and/or LLaVA-1.5-7B on a shard of the manifest, over all 28 conditions.

Safe to kill and restart at ANY moment:
  * every prediction is appended to a JSONL file and flushed every --flush-every evaluations
  * on start-up, every results_*.jsonl it can find (here + /kaggle/input/**) is read and
    already-finished (model, image, condition) triples are skipped
  * --budget-hours makes it stop cleanly BEFORE the platform's session limit hits

Typical use
  python run.py --smoke --models qwen --start 0 --end 3          # smoke test (never counts as results)
  python run.py --start 0 --end 100 --models qwen llava          # a real shard
  python run.py --mock --start 0 --end 5 --models qwen llava     # pipeline dry-run, no GPU, no model download
"""
import argparse
import glob
import json
import os
import sys
import time
import zlib

import distortions as D
from vqa_metric import vqa_accuracy

SYSTEM_PROMPT = "Answer the question directly and concisely based only on the visual information provided in the image."
MODEL_IDS = {"qwen": "Qwen/Qwen2-VL-7B-Instruct", "llava": "llava-hf/llava-1.5-7b-hf"}


# ----------------------------------------------------------------------------- data helpers
def find_data_dir(explicit):
    if explicit:
        return explicit
    hits = glob.glob("/kaggle/input/**/manifest.csv", recursive=True) + glob.glob("./**/manifest.csv", recursive=True)
    if not hits:
        sys.exit("manifest.csv not found. Attach the vlm400 dataset to the notebook, or pass --data <folder>.")
    return os.path.dirname(hits[0])


def load_manifest(path):
    import csv
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["idx"] = int(r["idx"])
            r["answers"] = json.loads(r["answers_json"])
            rows.append(r)
    rows.sort(key=lambda r: r["idx"])
    return rows


def load_done():
    """Set of (model, img, cond) that already have a prediction, from every results_*.jsonl we can see."""
    files = set(glob.glob("results_*.jsonl")) | set(glob.glob("/kaggle/input/**/results_*.jsonl", recursive=True))
    done, bad = set(), 0
    for fp in files:
        with open(fp, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if isinstance(r.get("pred"), str):
                        done.add((r["model"], r["img"], r["cond"]))
                except Exception:
                    bad += 1          # a half-written last line from a killed run; ignore it
    print(f"[resume] read {len(files)} results file(s): {len(done)} finished evaluations "
          f"({bad} unreadable line(s) ignored)", flush=True)
    return done


def open_append(path):
    """Open for append; if the file ends mid-line (killed while writing), start a fresh line first."""
    fresh_line_needed = False
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            fresh_line_needed = f.read(1) != b"\n"
    f = open(path, "a", encoding="utf-8")
    if fresh_line_needed:
        f.write("\n")
    return f


# ----------------------------------------------------------------------------- models
class MockModel:
    """No GPU. Fakes answers so you can test the whole pipeline (paths, resume, merge, analysis)."""
    def __init__(self, name):
        self.name = name

    def answer(self, pil, row, cond):
        steps = D.parse_condition(cond)
        sev = sum(l for _, l in steps)
        p = 0.85 - 0.07 * sev - (0.05 if self.name == "llava" else 0.0)
        if len(steps) == 2 and steps[0][0] == "jpeg" and steps[1][0] == "blur":
            p -= 0.10                                  # fake "order effect" so the analysis has something to find
        u = (zlib.crc32(f"{self.name}|{row['img_id']}|{cond}".encode()) & 0xFFFFFFFF) / 2**32
        from collections import Counter
        top = Counter(row["answers"]).most_common(1)[0][0]
        return top if u < max(p, 0.03) else "unknown"


class QwenVL:
    def __init__(self, dtype, max_pixels):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration
        self.torch = torch
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                                 llm_int8_skip_modules=["visual", "lm_head"])   # keep vision encoder in fp16
        print("[qwen] loading model (first time = big download)...", flush=True)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_IDS["qwen"], quantization_config=bnb, torch_dtype=dtype,
            device_map={"": 0}, attn_implementation="sdpa").eval()
        self.processor = AutoProcessor.from_pretrained(MODEL_IDS["qwen"], min_pixels=64 * 28 * 28, max_pixels=max_pixels)

    def answer(self, pil, row, cond, max_new_tokens=32):
        torch = self.torch
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["question"]}]},
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[pil], padding=True, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()


class LlavaVL:
    def __init__(self, dtype):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration
        self.torch, self.dtype = torch, dtype
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                                 llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"])
        print("[llava] loading model (first time = big download)...", flush=True)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            MODEL_IDS["llava"], quantization_config=bnb, torch_dtype=dtype, device_map={"": 0}).eval()
        self.processor = AutoProcessor.from_pretrained(MODEL_IDS["llava"])

    def answer(self, pil, row, cond, max_new_tokens=32):
        torch = self.torch
        # LLaVA-1.5 has no system role: the paper's system prompt goes at the start of the user turn
        prompt = f"USER: <image>\n{SYSTEM_PROMPT}\n{row['question']} ASSISTANT:"
        inputs = self.processor(images=pil, text=prompt, return_tensors="pt").to("cuda:0", self.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()


def load_model(name, args):
    if args.mock:
        return MockModel(name)
    import torch
    dtype = torch.float16 if args.compute_dtype == "fp16" else torch.bfloat16
    return QwenVL(dtype, args.qwen_max_pixels) if name == "qwen" else LlavaVL(dtype)


def free_model(model):
    import gc
    del model
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="folder with manifest.csv and images/ (auto-detected if omitted)")
    ap.add_argument("--start", type=int, default=0, help="first manifest idx (inclusive)")
    ap.add_argument("--end", type=int, default=400, help="last manifest idx (exclusive)")
    ap.add_argument("--models", nargs="+", default=["qwen", "llava"], choices=["qwen", "llava"])
    ap.add_argument("--budget-hours", type=float, default=4.5, help="stop cleanly after this long (0 = no limit)")
    ap.add_argument("--out-prefix", default="results")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--flush-every", type=int, default=25)
    ap.add_argument("--compute-dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--qwen-max-pixels", type=int, default=640 * 28 * 28)
    ap.add_argument("--mock", action="store_true", help="fake model, no GPU (pipeline dry-run)")
    ap.add_argument("--smoke", action="store_true", help="smoke test: verbose, ignores resume, writes smoke_*.jsonl")
    args = ap.parse_args()
    if args.smoke:
        args.out_prefix, args.budget_hours = "smoke", 0

    t_start = time.time()
    budget = args.budget_hours * 3600 if args.budget_hours > 0 else float("inf")

    data_dir = find_data_dir(args.data)
    manifest = [r for r in load_manifest(os.path.join(data_dir, "manifest.csv")) if args.start <= r["idx"] < args.end]
    if not manifest:
        sys.exit(f"no manifest rows with {args.start} <= idx < {args.end}")
    conds = D.build_conditions()
    out_path = f"{args.out_prefix}_{args.start}_{args.end}.jsonl"
    status_path = f"status_{args.start}_{args.end}.txt"
    done = set() if args.smoke else load_done()
    if args.smoke and os.path.exists(out_path):
        os.remove(out_path)

    print(f"[plan] data={data_dir} | images idx {args.start}-{args.end - 1} ({len(manifest)} images) | "
          f"models={args.models} | {len(conds)} conditions | out={out_path} | "
          f"budget={'none' if budget == float('inf') else f'{args.budget_hours} h'}", flush=True)

    fout = open_append(out_path)
    n_written, consec_err, stopped_by_budget = 0, 0, False
    smoke_acc = {}

    for mname in args.models:
        todo_total = sum(1 for r in manifest for c in conds if (mname, r["img_id"], c) not in done)
        if todo_total == 0:
            print(f"[{mname}] nothing left to do for this shard -- skipping", flush=True)
            continue
        print(f"[{mname}] {todo_total} evaluations to do", flush=True)
        model = load_model(mname, args)
        print(f"[{mname}] model ready after {(time.time() - t_start) / 60:.1f} min", flush=True)
        t_model, n_model = time.time(), 0

        for row in manifest:
            bgr = None
            for cond in conds:
                key = (mname, row["img_id"], cond)
                if key in done:
                    continue
                if time.time() - t_start > budget:
                    stopped_by_budget = True
                    break
                try:
                    if bgr is None:
                        bgr = D.load_bgr(os.path.join(data_dir, "images", row["img_id"]))
                    pil = D.make_condition(bgr, cond, row["img_id"])
                    t0 = time.time()
                    pred = model.answer(pil, row, cond, **({} if args.mock else {"max_new_tokens": args.max_new_tokens}))
                    dt = time.time() - t0
                except Exception as e:                      # OOM, bad image, anything: log, skip, retry next run
                    consec_err += 1
                    print(f"[{mname}] ERROR idx={row['idx']} {cond}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    if consec_err >= 10:
                        fout.flush()
                        open(status_path, "a").write(f"ABORTED after 10 consecutive errors ({mname})\n")
                        sys.exit("10 consecutive errors -- aborting so you can read the log. Progress is saved.")
                    continue
                consec_err = 0
                rec = {"model": mname, "img": row["img_id"], "idx": row["idx"], "cond": cond, "pred": pred, "t": round(dt, 3)}
                fout.write(json.dumps(rec) + "\n")
                done.add(key)
                n_written += 1
                n_model += 1
                if n_written % args.flush_every == 0:
                    fout.flush()
                    os.fsync(fout.fileno())
                if args.smoke:
                    acc = vqa_accuracy(pred, row["answers"])
                    smoke_acc.setdefault((mname, cond), []).append(acc)
                    print(f"  idx={row['idx']:>3} {cond:<18} {dt:5.2f}s acc={acc:.2f} pred={pred!r}   q={row['question']!r}", flush=True)
                elif n_model % 50 == 0:
                    rate = (time.time() - t_model) / n_model
                    left = todo_total - n_model
                    print(f"[{mname}] {n_model}/{todo_total} | {rate:.2f} s/eval | ETA {left * rate / 60:.0f} min | "
                          f"session {(time.time() - t_start) / 3600:.2f} h", flush=True)
            if stopped_by_budget:
                break

        fout.flush()
        os.fsync(fout.fileno())
        free_model(model)
        if stopped_by_budget:
            break

    fout.flush()
    os.fsync(fout.fileno())
    fout.close()

    remaining = sum(1 for m in args.models for r in manifest for c in conds if (m, r["img_id"], c) not in done)
    if args.smoke:
        print("\n===== SMOKE TEST SUMMARY =====")
        try:
            import torch
            if torch.cuda.is_available():
                print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        except Exception:
            pass
        for (m, c), v in sorted(smoke_acc.items()):
            if c in ("clean", "blur_L5", "noise_L5", "jpeg_L5"):
                print(f"{m:<6} {c:<10} mean acc over {len(v)} imgs = {sum(v) / len(v):.2f}")
        return
    if stopped_by_budget:
        msg = f"BUDGET_STOP: stopped cleanly after {(time.time() - t_start) / 3600:.2f} h; {remaining} evaluations still to do -> re-run to resume"
    elif remaining == 0:
        msg = f"COMPLETE: {n_written} new evaluations this session; shard {args.start}-{args.end} is finished"
    else:
        msg = f"INCOMPLETE: {remaining} evaluations missing (errors) -> re-run to retry them"
    print("\n" + msg, flush=True)
    open(status_path, "a").write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


if __name__ == "__main__":
    main()
