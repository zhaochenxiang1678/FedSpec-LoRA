import argparse
import copy
import json
import os
import random
import time
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

from fed_methods import aggregate_and_dispatch


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_prompt(ex):
    if ex.get("input"):
        return f"### Instruction:\n{ex['instruction']}\n\n### Input:\n{ex['input']}\n\n### Response:\n"
    return f"### Instruction:\n{ex['instruction']}\n\n### Response:\n"


def encode_examples(examples, tokenizer, max_len=384):
    encoded = []
    eos = tokenizer.eos_token or ""
    for ex in examples:
        prompt = format_prompt(ex)
        target = ex["output"].strip() + eos
        p_ids = tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=max_len - 32)["input_ids"]
        t_ids = tokenizer(target, add_special_tokens=False, truncation=True, max_length=128)["input_ids"]
        input_ids = (p_ids + t_ids)[:max_len]
        labels = ([-100] * len(p_ids) + t_ids)[:max_len]
        if any(x != -100 for x in labels):
            encoded.append({"input_ids": input_ids, "labels": labels})
    return encoded


def collate_batch(batch, pad_id):
    max_l = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, attn_mask = [], [], []
    for x in batch:
        pad_n = max_l - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_id] * pad_n)
        labels.append(x["labels"] + [-100] * pad_n)
        attn_mask.append([1] * len(x["input_ids"]) + [0] * pad_n)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attn_mask, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def get_lora_modules(model):
    """Return dict: layer_prefix -> module (having lora_A['default'], lora_B['default'], base_layer)."""
    mods = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
            mods[name] = mod
    return mods


def extract_lora_state(lora_mods, active_rank=None):
    state = {}
    for name, mod in lora_mods.items():
        A = mod.lora_A["default"].weight.detach().cpu().clone()
        B = mod.lora_B["default"].weight.detach().cpu().clone()
        if active_rank is not None:
            A = A[:active_rank, :].clone()
            B = B[:, :active_rank].clone()
        state[name] = {"A": A, "B": B}
    return state


def load_lora_state(lora_mods, state):
    for name, mod in lora_mods.items():
        wA = mod.lora_A["default"].weight.data
        wB = mod.lora_B["default"].weight.data
        sA = state[name]["A"].to(wA.device, dtype=wA.dtype)
        sB = state[name]["B"].to(wB.device, dtype=wB.dtype)
        wA.zero_()
        wB.zero_()
        rk = sA.shape[0]
        wA[:rk, :].copy_(sA)
        wB[:, :rk].copy_(sB)


def train_local(model, encoded_data, steps, batch_size, lr, pad_id, freeze_a=False, active_rank=None, seed=42):
    model.train()
    model.config.use_cache = False
    for n, p in model.named_parameters():
        if "lora_A" in n:
            p.requires_grad = not freeze_a
        elif "lora_B" in n:
            p.requires_grad = True
        else:
            p.requires_grad = False

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    losses = []
    n_data = len(encoded_data)
    for step in range(steps):
        batch = [encoded_data[rng.randrange(n_data)] for _ in range(batch_size)]
        input_ids, attn_mask, labels = collate_batch(batch, pad_id)
        input_ids = input_ids.cuda(non_blocking=True)
        attn_mask = attn_mask.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)

        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        loss = out.loss
        loss.backward()
        if active_rank is not None:
            for n, p in model.named_parameters():
                if p.grad is not None:
                    if "lora_A" in n and p.shape[0] > active_rank:
                        p.grad[active_rank:, :].zero_()
                    elif "lora_B" in n and p.shape[1] > active_rank:
                        p.grad[:, active_rank:].zero_()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if active_rank is not None:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if "lora_A" in n and p.shape[0] > active_rank:
                        p.data[active_rank:, :].zero_()
                    elif "lora_B" in n and p.shape[1] > active_rank:
                        p.data[:, active_rank:].zero_()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


@torch.no_grad()
def evaluate_loss(model, encoded_data, pad_id, batch_size=16):
    model.eval()
    losses = []
    for i in range(0, len(encoded_data), batch_size):
        batch = encoded_data[i:i + batch_size]
        input_ids, attn_mask, labels = collate_batch(batch, pad_id)
        out = model(
            input_ids=input_ids.cuda(non_blocking=True),
            attention_mask=attn_mask.cuda(non_blocking=True),
            labels=labels.cuda(non_blocking=True),
        )
        losses.append(float(out.loss.item()))
    return float(np.mean(losses)) if losses else 0.0


def normalize_ans(s):
    s = s.strip().lower()
    if not s:
        return ""
    first_line = s.splitlines()[0].strip()
    # strip trailing punctuation
    first_line = first_line.strip(".,!?:;\"'()[] ")
    return first_line


def match_cls(pred, gold, task):
    p = normalize_ans(pred)
    g = normalize_ans(gold)
    if p == g:
        return 1.0
    if task in ("sciq", "medqa", "arc"):
        # Match leading letter A/B/C/D
        if len(p) > 0 and p[0] == g[0] and (len(p) == 1 or p[1] in ".) :"):
            return 1.0
    elif task in ("sst2", "boolq", "finance", "legal"):
        if p.startswith(g):
            return 1.0
    elif task == "ag_news":
        if g in p:
            return 1.0
    return 0.0


@torch.no_grad()
def evaluate_generation(model, tokenizer, examples, metric="exact_match", batch_size=32):
    model.eval()
    model.config.use_cache = True
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    max_new = 8 if metric == "exact_match" else 64
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True) if metric == "rougeL" else None

    scores = []
    for i in range(0, len(examples), batch_size):
        batch = examples[i:i + batch_size]
        prompts = [format_prompt(ex) for ex in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=320).to("cuda")
        gen = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        prompt_len = enc["input_ids"].shape[1]
        preds = tokenizer.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)
        for pred, ex in zip(preds, batch):
            if metric == "exact_match":
                scores.append(match_cls(pred, ex["output"], ex["task"]))
            else:
                r = scorer.score(ex["output"], pred)["rougeL"].fmeasure
                scores.append(float(r))
    tokenizer.padding_side = orig_padding_side
    return float(np.mean(scores)) if scores else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--method", type=str, required=True)
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--local_steps", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--hetero_ranks", type=str, default="")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.7)
    ap.add_argument("--temp", type=float, default=5.0)
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    set_seed(args.seed)

    with open(args.data, "r", encoding="utf-8") as f:
        ds = json.load(f)
    metric = ds["metric"]
    clients = ds["clients"]
    global_test = ds["global_test"]
    K = len(clients)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
        trust_remote_code=True,
    )
    base_model.config.use_cache = True

    client_ranks = [int(x) for x in args.hetero_ranks.split(",")] if args.hetero_ranks else [args.rank] * K
    assert len(client_ranks) == K
    r_max = max(client_ranks)
    alpha_eff = int(r_max * (args.alpha / args.rank))

    lora_cfg = LoraConfig(
        r=r_max,
        lora_alpha=alpha_eff,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    if args.grad_ckpt:
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()
    model = get_peft_model(base_model, lora_cfg)
    lora_mods = get_lora_modules(model)
    lora_scaling = alpha_eff / r_max

    # Pre-encode datasets
    client_train_enc = [encode_examples(c["train"], tokenizer) for c in clients]
    client_test_enc = [encode_examples(c["test"], tokenizer) for c in clients]
    global_test_enc = encode_examples(global_test, tokenizer)

    # Initialize client states from initial LoRA (sliced to each client's rank)
    init_state = extract_lora_state(lora_mods)
    client_states = [
        {n: {"A": v["A"][:client_ranks[k], :].clone(), "B": v["B"][:, :client_ranks[k]].clone()} for n, v in init_state.items()}
        for k in range(K)
    ]
    global_state = copy.deepcopy(init_state)

    # Zero-shot baseline (round 0)
    zs_global = evaluate_generation(model, tokenizer, global_test, metric=metric, batch_size=32 if metric == "exact_match" else 16)
    print(f"[{args.method}] Zero-shot Global {metric}: {zs_global:.4f}", flush=True)

    history = []
    last_metrics = {}
    freeze_a = (args.method == "ffa_lora")

    for rnd in range(1, args.rounds + 1):
        round_losses = []
        updated_states = []
        for k in range(K):
            load_lora_state(lora_mods, client_states[k])
            rk = client_ranks[k] if args.hetero_ranks else None
            loss_k = train_local(
                model,
                client_train_enc[k],
                steps=args.local_steps,
                batch_size=args.batch_size,
                lr=args.lr,
                pad_id=pad_id,
                freeze_a=freeze_a,
                active_rank=rk,
                seed=args.seed + rnd * 100 + k,
            )
            round_losses.append(loss_k)
            updated_states.append(extract_lora_state(lora_mods, active_rank=rk))

        next_states, global_state, round_base_deltas, agg_metrics = aggregate_and_dispatch(
            updated_states,
            method=args.method,
            global_ref_state=global_state,
            prev_client_states=client_states,
            lora_scaling=lora_scaling,
            gamma=args.gamma,
            beta=args.beta,
            temp=args.temp,
            eta=args.eta,
            device="cuda",
        )
        # Apply incremental residual/exact sum to base weights for FedEx-LoRA and FLoRA
        if args.method in ("fedex_lora", "flora"):
            for name, delta in round_base_deltas.items():
                bw = lora_mods[name].base_layer.weight
                bw.data.add_(delta.to(bw.device, dtype=bw.dtype))

        client_states = next_states
        last_metrics = agg_metrics
        mean_loss = float(np.mean(round_losses))
        print(f"[{args.method}] Round {rnd}/{args.rounds} | mean_train_loss={mean_loss:.4f} | elapsed={time.time()-t0:.1f}s", flush=True)
        history.append({"round": rnd, "mean_train_loss": mean_loss})

    # Final Evaluation: Personalized (each client on its own test set) + Global
    pers_scores = []
    pers_losses = []
    bs_eval = 32 if metric == "exact_match" else 16
    for k in range(K):
        load_lora_state(lora_mods, client_states[k])
        sc = evaluate_generation(model, tokenizer, clients[k]["test"], metric=metric, batch_size=bs_eval)
        ls = evaluate_loss(model, client_test_enc[k], pad_id, batch_size=16)
        pers_scores.append(sc)
        pers_losses.append(ls)

    load_lora_state(lora_mods, global_state)
    global_score = evaluate_generation(model, tokenizer, global_test, metric=metric, batch_size=bs_eval)
    global_loss = evaluate_loss(model, global_test_enc, pad_id, batch_size=16)

    # Summarize Attention vs FFN diagnostics if available
    diag_summary = {}
    for key in ("consensus_scores", "module_coherence"):
        if last_metrics.get(key):
            attn_vals = [v for n, v in last_metrics[key].items() if any(t in n for t in ("q_proj", "k_proj", "v_proj", "o_proj"))]
            ffn_vals = [v for n, v in last_metrics[key].items() if any(t in n for t in ("gate_proj", "up_proj", "down_proj"))]
            diag_summary[key] = {
                "attn_mean": float(np.mean(attn_vals)) if attn_vals else 0.0,
                "ffn_mean": float(np.mean(ffn_vals)) if ffn_vals else 0.0,
                "all_mean": float(np.mean(list(last_metrics[key].values()))),
            }

    result = {
        "method": args.method,
        "data": os.path.basename(args.data),
        "metric": metric,
        "model": args.model,
        "rounds": args.rounds,
        "local_steps": args.local_steps,
        "seed": args.seed,
        "zero_shot_global": zs_global,
        "pers_mean": float(np.mean(pers_scores)),
        "pers_std": float(np.std(pers_scores)),
        "worst_client": float(np.min(pers_scores)),
        "per_client_scores": pers_scores,
        "pers_loss": float(np.mean(pers_losses)),
        "global_score": global_score,
        "global_loss": global_loss,
        "diagnostics": diag_summary,
        "layer_consensus": last_metrics.get("consensus_scores", {}),
        "elapsed_sec": round(time.time() - t0, 1),
        "history": history,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"=== DONE [{args.method}] on {result['data']} ===\n"
        f"  Pers-{metric}: {result['pers_mean']:.4f} (Worst: {result['worst_client']:.4f}, Loss: {result['pers_loss']:.4f})\n"
        f"  Glob-{metric}: {result['global_score']:.4f} (Loss: {result['global_loss']:.4f})\n"
        f"  Time: {result['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
