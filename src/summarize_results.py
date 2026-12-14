import glob
import json
import os
import sys


def main(res_dir):
    files = sorted(glob.glob(os.path.join(res_dir, "*.json")))
    if not files:
        print("No result files found in", res_dir)
        return
    by_data = {}
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            r = json.load(f)
        by_data.setdefault(r["data"], []).append(r)

    for data_name, rows in by_data.items():
        metric = rows[0]["metric"]
        zs = rows[0]["zero_shot_global"]
        print(f"\n================ {data_name} (metric={metric}, zero-shot={zs:.4f}) ================")
        header = f"{'Method':<14} | {'Pers-Mean':>9} | {'Worst-Cli':>9} | {'Glob-Score':>10} | {'Pers-Loss':>9} | {'Glob-Loss':>9} | {'Time(s)':>7}"
        print(header)
        print("-" * len(header))
        rows_sorted = sorted(rows, key=lambda x: x["pers_mean"], reverse=True)
        for r in rows_sorted:
            print(
                f"{r['method']:<14} | {r['pers_mean']:>9.4f} | {r['worst_client']:>9.4f} | "
                f"{r['global_score']:>10.4f} | {r['pers_loss']:>9.4f} | {r['global_loss']:>9.4f} | {r['elapsed_sec']:>7.1f}"
            )
            if r.get("diagnostics"):
                for k, v in r["diagnostics"].items():
                    print(f"   -> {k}: Attn={v['attn_mean']:.4f}, FFN={v['ffn_mean']:.4f}, All={v['all_mean']:.4f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/fedlora_exp/results")
