"""
run_fixed.py -- CORRECTED replication on a random subset of the answerable questions.

It is your original script with exactly four changes (everything else -- prompts, fp16, greedy decoding,
30 new tokens, condition names, output format -- is identical, so old and new results are comparable):

  FIX 1  resize to 448 px FIRST, then distort (originally: distort at native size, then resize).
         The model now sees images with exactly the specified blur / JPEG / noise strength.
  FIX 2  JPEG: the decoded image is converted BGR -> RGB (originally red and blue were swapped).
  FIX 3  Gaussian noise is seeded per (sample, condition, step): identical for both models, reproducible.
  FIX 4  Only ANSWERABLE questions, in a fixed random order (seed 42): any prefix is a random subset, so
         you can stop whenever the time budget runs out. Resumable: re-run the same command to continue.

Usage (three steps)
  python run_fixed.py prepare --n 150              # stream the dataset once, save the selected images (CPU, ~2-3 min)
  python run_fixed.py preview                      # contact sheet of the 28 conditions -> LOOK at it (CPU)
  python run_fixed.py run --model qwen  --n 150 --budget-min 100
  python run_fixed.py run --model llava --n 150 --budget-min 100
Add --mock to any step to test the plumbing without GPU / dataset download.
"""
import argparse
import gc
import json
import os
import sys
import time
import zlib

import cv2
import numpy as np
from PIL import Image

# (sample_id, first 40 characters of the question) for the answerable questions, in a fixed random order (seed 42)
SUBSET = [
    ('vizwiz_0137', 'What is on this piece of paper?  Thank y'),
    ('vizwiz_0232', 'Is it possible then that we have a blank'),
    ('vizwiz_0064', 'What is the person doing?'),
    ('vizwiz_0236', 'Is there any change to the monitor?'),
    ('vizwiz_0026', 'Can you tell me what these are please?'),
    ('vizwiz_0091', 'What does the small label on this disc s'),
    ('vizwiz_0195', 'What does the screen on my TV say?'),
    ('vizwiz_0003', 'Which one is the blue one?'),
    ('vizwiz_0096', 'Is this caffeinated or decaffeinated?'),
    ('vizwiz_0135', 'Can you please tell me what is displayed'),
    ('vizwiz_0326', 'just curious to see whether you could re'),
    ('vizwiz_0382', "My computer won't talk. Can you tell me "),
    ('vizwiz_0275', 'I have two questions for you. What is th'),
    ('vizwiz_0297', 'Where is the white cup?'),
    ('vizwiz_0377', 'What text is on the screen?'),
    ('vizwiz_0095', "Can you see what's on the screen?"),
    ('vizwiz_0252', 'What does this paper say?'),
    ('vizwiz_0352', 'Hi there are 4 sets of 5 numbers on this'),
    ('vizwiz_0005', 'What the screen says? Thank you.'),
    ('vizwiz_0325', 'Can you tell me what this warning is?'),
    ('vizwiz_0029', 'What does it say?'),
    ('vizwiz_0300', 'Please can you tell me what this writing'),
    ('vizwiz_0347', 'What does my computer screen show?'),
    ('vizwiz_0329', 'Can you tell us what this text says? Tha'),
    ('vizwiz_0263', 'What color is this?'),
    ('vizwiz_0241', 'Please tell me what the title of this bo'),
    ('vizwiz_0100', 'Can you see the dosage information? Than'),
    ('vizwiz_0011', 'What color is this'),
    ('vizwiz_0238', 'Is this?'),
    ('vizwiz_0079', 'What is this a medal for?'),
    ('vizwiz_0132', 'What does this message say?'),
    ('vizwiz_0025', 'I was wondering how ominous the sky is l'),
    ('vizwiz_0140', "Can you please describe to me what's on "),
    ('vizwiz_0390', 'Please tell me the model number from thi'),
    ('vizwiz_0317', "I'm sorry I'm in the hospital and I'm tr"),
    ('vizwiz_0080', 'What is this show? '),
    ('vizwiz_0161', 'What is in this picture?'),
    ('vizwiz_0072', 'what does the sky look like in this phot'),
    ('vizwiz_0328', 'What is written on the screen?'),
    ('vizwiz_0264', 'What does this say?'),
    ('vizwiz_0384', "What's on the screen?"),
    ('vizwiz_0023', 'Can you tell me what the error message i'),
    ('vizwiz_0266', 'What color is this paper?'),
    ('vizwiz_0171', 'What is the TV channel? '),
    ('vizwiz_0217', 'What is the person doing?'),
    ('vizwiz_0342', 'Can you please describe this picture to '),
    ('vizwiz_0216', 'Ok.  This is a picture with a different '),
    ('vizwiz_0162', 'What does this say?'),
    ('vizwiz_0306', 'Please tell what the title of this book '),
    ('vizwiz_0113', 'What are the letters I need to enter in?'),
    ('vizwiz_0208', 'Do the clouds look like storm clouds?'),
    ('vizwiz_0153', 'Can you tell me which medicine this is p'),
    ('vizwiz_0093', 'Is this picture clear, and where are we '),
    ('vizwiz_0001', 'Can you tell me what this medicine is pl'),
    ('vizwiz_0383', 'Well if this has a product name on it th'),
    ('vizwiz_0031', "Can anyone tell me what's actually on th"),
    ('vizwiz_0160', "Can you give me an idea of what's on the"),
    ('vizwiz_0204', 'What does this CD say?'),
    ('vizwiz_0389', 'What was that?'),
    ('vizwiz_0130', 'Can you see a bottle in this picture? An'),
    ('vizwiz_0320', 'What is written on the screen?'),
    ('vizwiz_0209', 'Do you see steak on this menu?'),
    ('vizwiz_0084', 'IS there a picture on this tv screen?'),
    ('vizwiz_0157', 'Yes, can you please tell me what this sc'),
    ('vizwiz_0239', 'is this?'),
    ('vizwiz_0036', 'What is the title of this book?'),
    ('vizwiz_0028', 'Is this a woman?>'),
    ('vizwiz_0355', 'What numbers are marked on this ticket?'),
    ('vizwiz_0291', 'Looking for properties to rent in my are'),
    ('vizwiz_0336', 'Can you please tell me what the computer'),
    ('vizwiz_0136', 'Tell me what this screen says because th'),
    ('vizwiz_0327', 'is there text on this side of the car?'),
    ('vizwiz_0225', 'What is on the screen?'),
    ('vizwiz_0099', 'Alright. If you could tell what the scre'),
    ('vizwiz_0274', 'What kind of piano appears in the image '),
    ('vizwiz_0259', 'What does this say?'),
    ('vizwiz_0115', 'What is this?'),
    ('vizwiz_0284', 'The computer is now on, is Windows comin'),
    ('vizwiz_0261', 'What is the computer screen showing?'),
    ('vizwiz_0272', "Can you please tell me what's on the scr"),
    ('vizwiz_0348', 'Is this computer actually on a state whe'),
    ('vizwiz_0343', 'What is on this page?'),
    ('vizwiz_0302', 'What is this T-shirt please?'),
    ('vizwiz_0075', 'Is there anything on the screen?'),
    ('vizwiz_0034', 'How big do you think my TV is? Thank you'),
    ('vizwiz_0349', 'Can you read the screen? Thank you.'),
    ('vizwiz_0256', 'What is this?'),
    ('vizwiz_0351', "ok as requested i've moved my camera to "),
    ('vizwiz_0134', 'What is this?'),
    ('vizwiz_0170', 'What color is this skirt?'),
    ('vizwiz_0358', 'Can you tell by looking at this, at the '),
    ('vizwiz_0215', "Please identify what's on the screen."),
    ('vizwiz_0356', 'Can you tell me what this medicine is, p'),
    ('vizwiz_0147', "Can you tell what's on this paper?"),
    ('vizwiz_0057', 'What is on the pillowcase?'),
    ('vizwiz_0370', 'Could you tell me if I need to hit enter'),
    ('vizwiz_0234', 'Can you tell us what the screen says?'),
    ('vizwiz_0112', 'Please describe this page. Thank you.'),
    ('vizwiz_0338', 'Can you read everything on my TV screen?'),
    ('vizwiz_0009', "Can you describe for me what's going on "),
    ('vizwiz_0061', 'What is this?'),
    ('vizwiz_0366', 'What CD is this?'),
    ('vizwiz_0203', 'Is the laptop screen open?'),
    ('vizwiz_0201', 'Can you read this seven day forecast and'),
    ('vizwiz_0269', 'What does this computer screen say?'),
    ('vizwiz_0258', 'OK, lets try this again and see if this '),
    ('vizwiz_0397', "What's on the screen?"),
    ('vizwiz_0273', 'What is this?'),
    ('vizwiz_0318', 'Is my computer screen lit up?'),
    ('vizwiz_0247', 'Can you tell me what this price tag says'),
    ('vizwiz_0262', 'Can you tell me the 1-800 number off thi'),
    ('vizwiz_0101', 'Is their text on this computer screen?'),
    ('vizwiz_0277', 'Can you tell me what the computer screen'),
    ('vizwiz_0312', 'Has that brought those buttons into focu'),
    ('vizwiz_0310', 'Can you please tell me the ETA or progre'),
    ('vizwiz_0270', 'Please tell me the name of this book?'),
    ('vizwiz_0139', 'What does this message say?'),
    ('vizwiz_0045', 'What is the expiration date on this bus '),
    ('vizwiz_0163', 'What is that word?'),
    ('vizwiz_0159', 'Help me with this capture.'),
    ('vizwiz_0022', 'Can you tell what this is?'),
    ('vizwiz_0165', 'What does the top of this pamphlet say?'),
    ('vizwiz_0398', "What's on the screen"),
    ('vizwiz_0248', 'What does the label say on this electron'),
    ('vizwiz_0183', 'Is there text or any identifying identif'),
    ('vizwiz_0077', "What's on my computer screen?"),
    ('vizwiz_0172', "What's on this channel?"),
    ('vizwiz_0114', 'Is it impossible for you to read the cap'),
    ('vizwiz_0184', 'Is it more in focus now?'),
    ('vizwiz_0194', 'Does it still say loading Windows or is '),
    ('vizwiz_0090', 'Is the dialogue more visible in that pic'),
    ('vizwiz_0192', 'What is this?'),
    ('vizwiz_0242', 'Computer screen showing?'),
    ('vizwiz_0333', 'Does my computer screen need cleaning?'),
    ('vizwiz_0321', "I'm trying to find the model number of t"),
    ('vizwiz_0053', "Hello there, are you able to see what's "),
    ('vizwiz_0359', 'can you tell what restaurant this is?'),
    ('vizwiz_0305', 'What is it?'),
    ('vizwiz_0154', 'What does this coupon say on it?'),
    ('vizwiz_0125', 'Can you tell me what this is a picture o'),
    ('vizwiz_0376', 'What is this thing?'),
    ('vizwiz_0032', 'Can you tell me what this is a picture o'),
    ('vizwiz_0102', "this is a picture of a home i'm planning"),
    ('vizwiz_0191', 'What are the letters to enter in to obta'),
    ('vizwiz_0156', "Can you tell what I'm playing?"),
    ('vizwiz_0295', "Don't know what the screen says. "),
    ('vizwiz_0037', 'Hi, I just wanted to confirm that these '),
    ('vizwiz_0196', 'What is this a picture of?'),
    ('vizwiz_0069', 'Can you tell me what this bottle says?'),
    ('vizwiz_0278', "tell me if there's text what it says on "),
    ('vizwiz_0243', 'Please tell us what the screen says on t'),
    ('vizwiz_0024', "Sometimes it does this too.  It's great "),
    ('vizwiz_0138', 'What does this say?What does this say?'),
    ('vizwiz_0176', "What's going on on the computer screen?"),
    ('vizwiz_0186', 'What is this CD?'),
    ('vizwiz_0049', 'What kind of pop is this?'),
    ('vizwiz_0197', 'Can you please tell me the 1-800 number '),
    ('vizwiz_0363', 'What is this item?'),
    ('vizwiz_0393', 'What gift card is this?'),
    ('vizwiz_0173', 'clouds in the sky look like'),
    ('vizwiz_0362', 'Can you please describe to me what this '),
    ('vizwiz_0085', 'please explain what is on this piece of '),
    ('vizwiz_0341', 'What is written on the back of this sofa'),
    ('vizwiz_0175', 'What does the text on this say?'),
    ('vizwiz_0371', 'What is this and what color is it?'),
    ('vizwiz_0088', 'Is there a button I need to press to mak'),
    ('vizwiz_0002', 'What is the title of this book? '),
    ('vizwiz_0145', 'Can you see the steak on this menu?'),
    ('vizwiz_0315', 'what is this?'),
    ('vizwiz_0240', "Can you please tell me what's on screen?"),
    ('vizwiz_0123', "Yeah, it should be fine, I'm just trying"),
    ('vizwiz_0229', 'Please tell me about this calendar? '),
    ('vizwiz_0378', 'Is it box?'),
    ('vizwiz_0340', "Tell me if there's text what it says on "),
    ('vizwiz_0108', 'What does this screen say?'),
    ('vizwiz_0298', 'Can you see a bottle in this picture and'),
    ('vizwiz_0394', 'What is this?'),
    ('vizwiz_0319', 'There should be a skin of a document on '),
    ('vizwiz_0267', 'What is this item?'),
    ('vizwiz_0127', 'What does the screen say?'),
    ('vizwiz_0122', 'What is this item?'),
    ('vizwiz_0048', 'What store is this?'),
    ('vizwiz_0018', 'What is the computer doing?'),
    ('vizwiz_0021', "What is this color and pattern? There's "),
    ('vizwiz_0231', 'Just curious to see whether you could re'),
    ('vizwiz_0316', 'can you tell me what this is a picture o'),
    ('vizwiz_0047', 'what is this we taking a picture of?'),
    ('vizwiz_0285', 'Is the dialogue there now?'),
    ('vizwiz_0350', 'There are four sets of five numbers on t'),
    ('vizwiz_0054', "What's the name of the drink?"),
    ('vizwiz_0380', 'What is this? What is this?'),
    ('vizwiz_0078', "Can see what's on the screen, like is it"),
    ('vizwiz_0124', 'What drink is this?'),
    ('vizwiz_0133', 'Can you tell us what this screen says? T'),
    ('vizwiz_0144', 'What does this say?  Thank you.'),
    ('vizwiz_0381', 'What does the error message say?'),
    ('vizwiz_0015', 'Which one of these items is the children'),
    ('vizwiz_0060', 'Please tell me the them of this book'),
    ('vizwiz_0335', 'What is the computer screen showing?'),
]

SYSTEM_PROMPT = "Answer the question directly and concisely based only on the visual information provided in the image."
MAX_DIM = 448
IMG_DIR = "./subset_images"
META_FILE = "./subset_meta.json"

# ----------------------------------------------------------------------------- conditions (unchanged)
def build_conditions():
    conds = ["clean"]
    for dist in ["blur", "jpeg", "noise"]:
        for lvl in range(1, 6):
            conds.append(f"single_{dist}_lvl{lvl}")
    for op1, op2 in [("blur", "jpeg"), ("jpeg", "blur"), ("blur", "noise"), ("noise", "blur"), ("jpeg", "noise"), ("noise", "jpeg")]:
        for lvl in [2, 3]:
            conds.append(f"compound_{op1}{lvl}_{op2}{lvl}")
    assert len(conds) == 28
    return conds


BLUR = {1: 1.0, 2: 3.0, 3: 5.0, 4: 7.0, 5: 9.0}
JPEG = {1: 75, 2: 59, 3: 43, 4: 27, 5: 11}
NOISE = {1: 10.0, 2: 20.0, 3: 30.0, 4: 40.0, 5: 50.0}


def _seed(sample_id, cond, step):
    # crc32 is stable across machines and processes (never use Python's hash() for this)
    return zlib.crc32(f"{sample_id}|{cond}|{step}".encode()) & 0xFFFFFFFF


def _apply_single(image, code, lvl, seed):
    """image: uint8 RGB array in, uint8 RGB array out."""
    if code == "blur":
        sigma = BLUR[lvl]
        ksize = int(round(sigma * 4) + 1)          # same kernel rule as the original run
        if ksize % 2 == 0:
            ksize += 1
        return cv2.GaussianBlur(image, (ksize, ksize), sigma)
    if code == "jpeg":
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), JPEG[lvl]])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        dec_bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return cv2.cvtColor(dec_bgr, cv2.COLOR_BGR2RGB)          # FIX 2
    if code == "noise":
        rng = np.random.default_rng(seed)                          # FIX 3
        noisy = image.astype(np.float32) + rng.normal(0, NOISE[lvl], image.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    return image


def apply_distortion(img_np, cond, sample_id):
    if cond == "clean":
        return img_np
    parts = cond.split("_")
    if parts[0] == "single":
        return _apply_single(img_np, parts[1], int(parts[2].replace("lvl", "")), _seed(sample_id, cond, 0))
    if parts[0] == "compound":
        op1, l1, op2, l2 = parts[1][:-1], int(parts[1][-1]), parts[2][:-1], int(parts[2][-1])
        tmp = _apply_single(img_np, op1, l1, _seed(sample_id, cond, 0))
        return _apply_single(tmp, op2, l2, _seed(sample_id, cond, 1))
    return img_np


def resize_if_large(pil_img, max_dim=MAX_DIM):
    w, h = pil_img.size
    if max(w, h) > max_dim:
        s = max_dim / max(w, h)
        return pil_img.resize((int(w * s), int(h * s)), Image.Resampling.LANCZOS)
    return pil_img


# ----------------------------------------------------------------------------- step 1: prepare
def cmd_prepare(args):
    os.makedirs(IMG_DIR, exist_ok=True)
    wanted = dict(SUBSET[: args.n])
    meta = {}
    if args.mock:
        rng = np.random.default_rng(0)
        for sid, qpre in list(wanted.items()):
            arr = (rng.random((300, 400, 3)) * 90 + 80).astype(np.uint8)
            cv2.putText(arr, sid[-4:], (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6)
            cv2.rectangle(arr, (60, 200), (200, 280), (255, 0, 0), -1)      # a pure RED block (RGB)
            Image.fromarray(arr).save(f"{IMG_DIR}/{sid}.png")
            meta[sid] = dict(sample_id=sid, question=qpre, answers=["yes"] * 10)
    else:
        from datasets import load_dataset
        ds = load_dataset("lmms-lab/VizWiz-VQA", split="val", streaming=True)
        processed, mismatches = 0, 0
        for item in iter(ds):
            if processed >= 400 or len(meta) == len(wanted):
                break
            img = item.get("image") or item.get("image_path")
            question = item.get("question")
            answers = item.get("answers", [])
            if img is None or question is None:
                continue
            if isinstance(img, str):
                try:
                    img = Image.open(img)
                except Exception:
                    continue
            sid = f"vizwiz_{processed:04d}"
            processed += 1
            if sid in wanted:
                if not question.startswith(wanted[sid][:30]):
                    mismatches += 1
                    print(f"WARNING: question mismatch for {sid}: expected '{wanted[sid]}', got '{question[:40]}'")
                    continue
                resize_if_large(img.convert("RGB")).save(f"{IMG_DIR}/{sid}.png")       # lossless, already resized (FIX 1)
                meta[sid] = dict(sample_id=sid, question=question, answers=[str(a["answer"] if isinstance(a, dict) else a) for a in answers])
                if len(meta) % 25 == 0:
                    print(f"  saved {len(meta)}/{len(wanted)}", flush=True)
        if mismatches:
            print(f"{mismatches} sample(s) did not match the original run's question and were skipped.")
    json.dump(meta, open(META_FILE, "w"), indent=1)
    print(f"prepared {len(meta)} images in {IMG_DIR}/ and {META_FILE}")


# ----------------------------------------------------------------------------- step 2: preview
def cmd_preview(args):
    from PIL import ImageDraw
    meta = json.load(open(META_FILE))
    sid = next(s for s, _ in SUBSET if s in meta)
    base = np.array(Image.open(f"{IMG_DIR}/{sid}.png").convert("RGB"))
    conds = build_conditions()
    t = 200
    sheet = Image.new("RGB", (7 * t, 4 * (t + 16)), "white")
    d = ImageDraw.Draw(sheet)
    for i, c in enumerate(conds):
        im = Image.fromarray(apply_distortion(base, c, sid))
        im.thumbnail((t, t))
        x, y = (i % 7) * t, (i // 7) * (t + 16)
        sheet.paste(im, (x, y + 16))
        d.text((x + 3, y + 2), c.replace("single_", "").replace("compound_", "c_"), fill="black")
    sheet.save("preview_fixed.png")
    print(f"saved preview_fixed.png (image {sid}). Check: colours look normal in every JPEG tile, blur/noise clearly grow with level.")


# ----------------------------------------------------------------------------- step 3: run
def load_model(name, mock=False):
    if mock:
        def infer(pil, question):
            a = np.asarray(pil)
            return "yes" if (zlib.crc32(a.tobytes()) % 3) else "no"
        return infer
    import torch

    if name == "qwen":
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        model_id = "Qwen/Qwen2-VL-7B-Instruct"
        processor = AutoProcessor.from_pretrained(model_id)
        model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")

        def infer(pil, question):
            messages = [{"role": "user", "content": [
                {"type": "image", "image": pil},
                {"type": "text", "text": f"{SYSTEM_PROMPT}\nQuestion: {question}"}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                output_ids = model.generate(**inputs, max_new_tokens=30, do_sample=False, temperature=0.0)
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, output_ids)]
            return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
        return infer

    from transformers import AutoProcessor, LlavaForConditionalGeneration
    model_id = "llava-hf/llava-1.5-7b-hf"
    processor = AutoProcessor.from_pretrained(model_id)
    model = LlavaForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")

    def infer(pil, question):
        prompt = f"USER: <image>\n{SYSTEM_PROMPT}\nQuestion: {question}\nASSISTANT:"
        inputs = processor(text=prompt, images=pil, return_tensors="pt").to("cuda")
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=30, do_sample=False, temperature=0.0)
        n_in = inputs["input_ids"].shape[1]
        return processor.decode(output_ids[0][n_in:], skip_special_tokens=True).strip()
    return infer


def save_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=4)
    os.replace(tmp, path)


def cmd_run(args):
    meta = json.load(open(META_FILE))
    order = [s for s, _ in SUBSET[: args.n] if s in meta]
    out_file = f"./vizwiz_{args.model}_fixed.json"
    conds = build_conditions()
    results = json.load(open(out_file)) if os.path.exists(out_file) else []
    done = {r["sample_id"] for r in results if all(c in r["evaluations"] for c in conds)}
    results = [r for r in results if r["sample_id"] in done]
    todo = [s for s in order if s not in done]
    print(f"[{args.model}] {len(done)} samples already done, {len(todo)} to do (of {len(order)}). "
          f"Budget: {args.budget_min} min. Output: {out_file}", flush=True)
    if not todo:
        print("nothing to do")
        return

    infer = load_model(args.model, args.mock)
    t0 = time.time()
    n_new, n_err = 0, 0
    for sid in todo:
        if args.budget_min and (time.time() - t0) / 60 > args.budget_min:
            print(f"BUDGET REACHED after {(time.time() - t0) / 60:.1f} min -- stopped cleanly. "
                  f"{len(results)} samples saved. Re-run the same command to continue.", flush=True)
            break
        m = meta[sid]
        base = np.array(Image.open(f"{IMG_DIR}/{sid}.png").convert("RGB"))
        rec = {"sample_id": sid, "question": m["question"], "ground_truth_answers": m["answers"], "evaluations": {}}
        ts = time.time()
        for cond in conds:
            try:
                pil = Image.fromarray(apply_distortion(base, cond, sid))     # no second resize (FIX 1)
                rec["evaluations"][cond] = infer(pil, m["question"])
            except Exception as e:
                rec["evaluations"][cond] = f"ERROR: {str(e)}"
                n_err += 1
            if not args.mock:
                import torch
                torch.cuda.empty_cache()
            gc.collect()
        results.append(rec)
        n_new += 1
        save_atomic(out_file, results)
        el = (time.time() - t0) / 60
        per = el / n_new
        print(f"[{args.model}] {len(results)}/{len(order)} done | {time.time() - ts:.0f}s for this sample | "
              f"{el:.1f} min elapsed | ~{per * (len(todo) - n_new):.0f} min for the rest | errors so far: {n_err}", flush=True)
        if n_err >= 30 and n_new <= 2:
            print("Too many errors right at the start -- stopping so you can read them.")
            break
    print(f"finished this session: {n_new} new samples; file has {len(results)} samples; {n_err} ERROR evaluations")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "preview", "run"])
    ap.add_argument("--model", choices=["qwen", "llava"])
    ap.add_argument("--n", type=int, default=150, help="use the first n samples of the fixed random order")
    ap.add_argument("--budget-min", type=float, default=0, help="stop cleanly after this many minutes (0 = no limit)")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    if args.cmd == "run" and not args.model:
        sys.exit("--model qwen|llava is required for 'run'")
    {"prepare": cmd_prepare, "preview": cmd_preview, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
