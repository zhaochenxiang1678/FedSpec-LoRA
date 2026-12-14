import json
import os
import random
import numpy as np
from datasets import load_dataset


def build_cross_domain_4silo(out_dir, train_per_client=150, test_per_client=50, seed=42):
    rng = random.Random(seed)
    pools = {}

    # 1. Medical: USMLE 4-option clinical QA
    print("Loading Medical (GBaker/MedQA-USMLE-4-options)...", flush=True)
    med = load_dataset("GBaker/MedQA-USMLE-4-options", split="train")
    med_items = []
    for ex in med:
        opts = ex["options"]
        if not all(k in opts for k in ("A", "B", "C", "D")):
            continue
        ans = ex["answer_idx"].strip().upper()
        if ans not in ("A", "B", "C", "D"):
            continue
        opts_str = "\n".join([f"{k}. {opts[k]}" for k in ("A", "B", "C", "D")])
        med_items.append({
            "task": "medqa",
            "instruction": "Answer the medical board exam question with only the letter (A, B, C, or D).",
            "input": f"Question: {ex['question'][:500]}\n{opts_str}",
            "output": ans,
        })
    rng.shuffle(med_items)
    pools["medqa"] = med_items[:600]

    # 2. Finance: Twitter Financial News Sentiment
    print("Loading Finance (zeroshot/twitter-financial-news-sentiment)...", flush=True)
    fin = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
    fin_map = {0: "Bearish", 1: "Bullish", 2: "Neutral"}
    by_lbl = {0: [], 1: [], 2: []}
    for ex in fin:
        lbl = ex["label"]
        if lbl in by_lbl:
            by_lbl[lbl].append({
                "task": "finance",
                "instruction": "Classify the financial market sentiment of the headline as Bearish, Bullish, or Neutral. Answer with one word only.",
                "input": ex["text"][:350],
                "output": fin_map[lbl],
            })
    fin_items = []
    for lbl in (0, 1, 2):
        rng.shuffle(by_lbl[lbl])
        fin_items.extend(by_lbl[lbl][:200])
    rng.shuffle(fin_items)
    pools["finance"] = fin_items

    # 3. Legal: LexGLUE Unfair Terms of Service (balanced unfair vs fair)
    print("Loading Legal (coastalcph/lex_glue unfair_tos)...", flush=True)
    leg = load_dataset("coastalcph/lex_glue", "unfair_tos", split="train")
    unfair, fair = [], []
    for ex in leg:
        is_unfair = len(ex["labels"]) > 0
        item = {
            "task": "legal",
            "instruction": "Determine whether the following Terms of Service clause is legally 'unfair' or 'fair' to consumers. Answer with one word only.",
            "input": ex["text"][:450],
            "output": "unfair" if is_unfair else "fair",
        }
        (unfair if is_unfair else fair).append(item)
    rng.shuffle(unfair)
    rng.shuffle(fair)
    leg_items = unfair[:300] + fair[:300]
    rng.shuffle(leg_items)
    pools["legal"] = leg_items

    # 4. Science Reasoning: ARC-Challenge
    print("Loading Science (allenai/ai2_arc ARC-Challenge)...", flush=True)
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    arc_val = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = []
    num2let = {"1": "A", "2": "B", "3": "C", "4": "D"}
    for ds_part in (arc, arc_val):
        for ex in ds_part:
            labels = [num2let.get(x, x) for x in ex["choices"]["label"]]
            texts = ex["choices"]["text"]
            ans = num2let.get(ex["answerKey"], ex["answerKey"]).strip().upper()
            if len(labels) != 4 or ans not in ("A", "B", "C", "D"):
                continue
            opts_str = "\n".join([f"{l}. {t}" for l, t in zip(labels, texts)])
            arc_items.append({
                "task": "arc",
                "instruction": "Answer the challenging science question with only the letter (A, B, C, or D).",
                "input": f"Question: {ex['question'][:450]}\n{opts_str}",
                "output": ans,
            })
    rng.shuffle(arc_items)
    pools["arc"] = arc_items[:600]

    # Strict Cross-Silo Partition: 8 clients = 2 disjoint clients per domain
    domains = ["medqa", "finance", "legal", "arc"]
    clients = []
    global_test = []
    cid = 0
    for dom in domains:
        items = pools[dom]
        need = 2 * (train_per_client + test_per_client)
        assert len(items) >= need, f"{dom} only has {len(items)} < {need}"
        # Global test: 50 held-out items (take from the two clients' test sets: 25 each)
        for sub in range(2):
            base = sub * (train_per_client + test_per_client)
            c_train = items[base : base + train_per_client]
            c_test = items[base + train_per_client : base + train_per_client + test_per_client]
            clients.append({
                "client_id": cid,
                "task_dist": {d: (1.0 if d == dom else 0.0) for d in domains},
                "train": c_train,
                "test": c_test,
            })
            global_test.extend(c_test[:25])
            cid += 1

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "cross_domain_4silo.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"tasks": domains, "metric": "exact_match", "clients": clients, "global_test": global_test}, f, ensure_ascii=False, indent=2)
    print(f"Saved {path} (8 strict cross-silo clients across {domains}, global_test={len(global_test)})", flush=True)


if __name__ == "__main__":
    build_cross_domain_4silo("/root/autodl-tmp/fedlora_exp/data")
