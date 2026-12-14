import json
import os
import random
import numpy as np
from datasets import load_dataset


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def dirichlet_partition(task_pools, num_clients, alpha, train_per_client, test_per_client, seed=42):
    """
    task_pools: dict[task_name] -> list of {"instruction", "input", "output", "task"}
    Splits each task pool into train/test first, then assigns each client a Dirichlet mixture
    over tasks, sampling train_per_client and test_per_client from that exact mixture.
    """
    rng = np.random.default_rng(seed)
    tasks = sorted(task_pools.keys())
    num_tasks = len(tasks)

    train_pools = {}
    test_pools = {}
    for t in tasks:
        items = list(task_pools[t])
        rng.shuffle(items)
        split_idx = int(len(items) * 0.75)
        train_pools[t] = items[:split_idx]
        test_pools[t] = items[split_idx:]

    # Sample client task proportions via Dirichlet(alpha)
    # Ensure every task has strong representation across clients
    props = rng.dirichlet([alpha] * num_tasks, size=num_clients)
    # Guarantee each task is dominant for at least one client when num_clients >= num_tasks
    if num_clients >= num_tasks:
        for i in range(num_tasks):
            dom = np.zeros(num_tasks)
            dom[i] = 0.80
            rem = rng.dirichlet([1.0] * (num_tasks - 1)) * 0.20
            idx = 0
            for j in range(num_tasks):
                if j != i:
                    dom[j] = rem[idx]
                    idx += 1
            props[i] = dom

    train_ptrs = {t: 0 for t in tasks}
    test_ptrs = {t: 0 for t in tasks}

    def sample_from_pool(pool, ptrs, t, n):
        out = []
        p = pool[t]
        for _ in range(n):
            out.append(p[ptrs[t] % len(p)])
            ptrs[t] += 1
        return out

    clients = []
    global_test = []
    for cid in range(num_clients):
        p = props[cid]
        tr_counts = np.round(p * train_per_client).astype(int)
        tr_counts[np.argmax(p)] += train_per_client - tr_counts.sum()
        te_counts = np.round(p * test_per_client).astype(int)
        te_counts[np.argmax(p)] += test_per_client - te_counts.sum()

        c_train, c_test = [], []
        for t_idx, t in enumerate(tasks):
            c_train.extend(sample_from_pool(train_pools, train_ptrs, t, int(tr_counts[t_idx])))
            c_test.extend(sample_from_pool(test_pools, test_ptrs, t, int(te_counts[t_idx])))
        rng.shuffle(c_train)
        rng.shuffle(c_test)
        clients.append({
            "client_id": cid,
            "task_dist": {tasks[j]: round(float(p[j]), 3) for j in range(num_tasks)},
            "train": c_train,
            "test": c_test,
        })

    # Balanced global test set (40 per task)
    per_task_global = max(30, 160 // num_tasks)
    for t in tasks:
        global_test.extend(test_pools[t][:per_task_global])

    return {"tasks": tasks, "clients": clients, "global_test": global_test}


def build_multitask_cls(out_dir, num_clients=8, alpha=0.15, train_per_client=120, test_per_client=40, seed=42):
    print("Building multitask_cls benchmark (SST-2, AGNews, BoolQ, SciQ)...")
    set_seed(seed)
    pools = {}

    # 1. SST-2
    sst = load_dataset("nyu-mll/glue", "sst2", split="train[:2000]")
    pools["sst2"] = [
        {
            "task": "sst2",
            "instruction": "Classify the sentiment of the following sentence as either 'positive' or 'negative'. Answer with one word only.",
            "input": ex["sentence"],
            "output": "positive" if ex["label"] == 1 else "negative",
        }
        for ex in sst
    ]

    # 2. AG News
    ag_map = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
    ag = load_dataset("fancyzhx/ag_news", split="train[:2000]")
    pools["ag_news"] = [
        {
            "task": "ag_news",
            "instruction": "Classify the news article into one category: World, Sports, Business, or Sci/Tech. Answer with the category name only.",
            "input": ex["text"][:400],
            "output": ag_map[ex["label"]],
        }
        for ex in ag
    ]

    # 3. BoolQ
    bq = load_dataset("google/boolq", split="train[:2000]")
    pools["boolq"] = [
        {
            "task": "boolq",
            "instruction": "Read the passage and answer the yes/no question. Answer with 'yes' or 'no' only.",
            "input": f"Passage: {ex['passage'][:450]}\nQuestion: {ex['question']}",
            "output": "yes" if ex["answer"] else "no",
        }
        for ex in bq
    ]

    # 4. SciQ (4-way multiple choice)
    sciq = load_dataset("allenai/sciq", split="train[:2000]")
    rng = random.Random(seed)
    sciq_items = []
    for ex in sciq:
        choices = [ex["correct_answer"], ex["distractor1"], ex["distractor2"], ex["distractor3"]]
        rng.shuffle(choices)
        ans_letter = ["A", "B", "C", "D"][choices.index(ex["correct_answer"])]
        opts_str = "\n".join([f"{lbl}. {c}" for lbl, c in zip(["A", "B", "C", "D"], choices)])
        sciq_items.append({
            "task": "sciq",
            "instruction": "Answer the science multiple-choice question with only the letter (A, B, C, or D).",
            "input": f"Question: {ex['question']}\n{opts_str}",
            "output": ans_letter,
        })
    pools["sciq"] = sciq_items

    data = dirichlet_partition(pools, num_clients, alpha, train_per_client, test_per_client, seed)
    data["metric"] = "exact_match"
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "multitask_cls.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Saved {path} ({num_clients} clients)")


def build_dolly_noniid(out_dir, num_clients=8, alpha=0.1, train_per_client=100, test_per_client=25, seed=42):
    print("Building dolly_noniid benchmark (Databricks Dolly-15k)...")
    set_seed(seed)
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    pools = {}
    for ex in ds:
        cat = ex["category"]
        if not ex["response"] or len(ex["response"].strip()) < 5:
            continue
        pools.setdefault(cat, []).append({
            "task": cat,
            "instruction": ex["instruction"].strip(),
            "input": ex["context"].strip()[:500] if ex["context"] else "",
            "output": ex["response"].strip()[:400],
        })

    data = dirichlet_partition(pools, num_clients, alpha, train_per_client, test_per_client, seed)
    data["metric"] = "rougeL"
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "dolly_noniid.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Saved {path} ({num_clients} clients, categories={len(pools)})")


if __name__ == "__main__":
    out_dir = "/root/autodl-tmp/fedlora_exp/data"
    build_multitask_cls(out_dir)
    build_dolly_noniid(out_dir)
