import math
import torch


def _low_rank_sum_svd(Bs, As, weights, rank):
    """
    Exact top-r SVD of sum_k weights[k] * (Bs[k] @ As[k]) without materializing d_out x d_in.
    Bs[k]: [d_out, r_k], As[k]: [r_k, d_in] (float32 on GPU/CPU).
    Returns U: [d_out, r], S: [r], Vh: [r, d_in].
    """
    weighted_Bs = []
    weighted_As = []
    for B, A, w in zip(Bs, As, weights):
        if w == 0.0:
            continue
        sign = 1.0 if w >= 0 else -1.0
        sw = math.sqrt(abs(w))
        weighted_Bs.append(B * (sign * sw))
        weighted_As.append(A * sw)

    B_cat = torch.cat(weighted_Bs, dim=1)  # [d_out, R]
    A_cat = torch.cat(weighted_As, dim=0)  # [R, d_in]

    Q_B, R_B = torch.linalg.qr(B_cat, mode="reduced")        # Q_B: [d_out, R], R_B: [R, R]
    Q_A, R_A = torch.linalg.qr(A_cat.T, mode="reduced")      # Q_A: [d_in, R], R_A: [R, R]
    M = R_B @ R_A.T                                          # [R, R]
    U_m, S, Vh_m = torch.linalg.svd(M, full_matrices=False)  # [R, R]

    r_eff = min(rank, S.shape[0])
    U = Q_B @ U_m[:, :r_eff]
    S = S[:r_eff]
    Vh = Vh_m[:r_eff, :] @ Q_A.T
    return U, S, Vh


def _svd_to_BA(U, S, Vh, rank):
    """Factorize U @ diag(S) @ Vh into (B, A) of exact rank `rank`."""
    d_out, r_eff = U.shape
    d_in = Vh.shape[1]
    sqrt_s = torch.sqrt(torch.clamp(S, min=0.0))
    B = U * sqrt_s.unsqueeze(0)
    A = sqrt_s.unsqueeze(1) * Vh
    if r_eff < rank:
        pad = rank - r_eff
        B = torch.cat([B, torch.zeros((d_out, pad), device=B.device, dtype=B.dtype)], dim=1)
        A = torch.cat([A, torch.zeros((pad, d_in), device=A.device, dtype=A.dtype)], dim=0)
    return B, A


def _svd_to_BA_asym(U, S, Vh, rank, scale_a=1.0):
    """Asymmetric scale-preserving factorization: A = scale_a * Vh, B = (1/scale_a) * U @ diag(S).
    Preserves LoRA's native ||A|| >> ||B|| gradient dynamics under AdamW (prevents sqrt(S) LR collapse).
    """
    d_out, r_eff = U.shape
    d_in = Vh.shape[1]
    sa = max(float(scale_a), 1e-4)
    B = U * (S / sa).unsqueeze(0)
    A = sa * Vh
    if r_eff < rank:
        pad = rank - r_eff
        B = torch.cat([B, torch.zeros((d_out, pad), device=B.device, dtype=B.dtype)], dim=1)
        A = torch.cat([A, torch.zeros((pad, d_in), device=A.device, dtype=A.dtype)], dim=0)
    return B, A


def _low_rank_frobenius_inner(B1, A1, B2, A2):
    """Exact <B1 A1, B2 A2>_F = tr((B1^T B2) (A2 A1^T)) in O(r^2 (d_out + d_in))."""
    return torch.sum((B1.T @ B2) * (A1 @ A2.T))


def _low_rank_frobenius_norm(B, A):
    val = _low_rank_frobenius_inner(B, A, B, A)
    return torch.sqrt(torch.clamp(val, min=0.0))


@torch.no_grad()
def aggregate_and_dispatch(
    client_states,
    method,
    weights=None,
    global_ref_state=None,
    prev_client_states=None,
    base_deltas=None,
    lora_scaling=2.0,
    gamma=1.0,
    beta=0.7,
    temp=5.0,
    eta=1.0,
    device="cuda",
):
    """
    client_states: list of K dicts, each mapping layer_prefix -> {"A": tensor [r, d_in], "B": tensor [d_out, r]}
    method: one of ['local', 'fedit', 'ffa_lora', 'fedsa_lora', 'fedex_lora', 'fedspec', 'fedalign', 'fedmod']
    Returns:
      next_client_states: list of K dicts (for each client's next round)
      global_state: dict of global LoRA (for global eval & next-round reference)
      base_deltas: dict of accumulated base weight residuals (used by fedex_lora)
      metrics: dict of diagnostic stats (e.g. mean consensus c_j, module coherence rho)
    """
    K = len(client_states)
    if weights is None:
        weights = [1.0 / K] * K
    layer_names = list(client_states[0].keys())

    next_client_states = [{} for _ in range(K)]
    global_state = {}
    if base_deltas is None:
        base_deltas = {}
    metrics = {"consensus_scores": {}, "module_coherence": {}}

    for name in layer_names:
        As = [client_states[k][name]["A"].to(device=device, dtype=torch.float32) for k in range(K)]
        Bs = [client_states[k][name]["B"].to(device=device, dtype=torch.float32) for k in range(K)]
        rank = As[0].shape[0]

        if method == "local":
            r_max = max(A.shape[0] for A in As)
            if all(A.shape[0] == r_max for A in As):
                A_avg = sum(w * A for w, A in zip(weights, As))
                B_avg = sum(w * B for w, B in zip(weights, Bs))
            else:
                U_g, S_g, Vh_g = _low_rank_sum_svd(Bs, As, weights, r_max)
                B_avg, A_avg = _svd_to_BA(U_g, S_g, Vh_g, r_max)
            global_state[name] = {"A": A_avg.cpu(), "B": B_avg.cpu()}
            for k in range(K):
                next_client_states[k][name] = {"A": As[k].cpu(), "B": Bs[k].cpu()}

        elif method == "fedit_pad":
            # Zero-padding FedIT baseline for heterogeneous ranks
            r_max = max(A.shape[0] for A in As)
            d_out = Bs[0].shape[0]
            d_in = As[0].shape[1]
            A_pad_sum = torch.zeros((r_max, d_in), device=device, dtype=torch.float32)
            B_pad_sum = torch.zeros((d_out, r_max), device=device, dtype=torch.float32)
            for w, B, A in zip(weights, Bs, As):
                rk = A.shape[0]
                A_pad_sum[:rk, :] += w * A
                B_pad_sum[:, :rk] += w * B
            global_state[name] = {"A": A_pad_sum.cpu(), "B": B_pad_sum.cpu()}
            for k in range(K):
                rk = As[k].shape[0]
                next_client_states[k][name] = {"A": A_pad_sum[:rk, :].cpu().clone(), "B": B_pad_sum[:, :rk].cpu().clone()}

        elif method == "fedit":
            A_avg = sum(w * A for w, A in zip(weights, As))
            B_avg = sum(w * B for w, B in zip(weights, Bs))
            global_state[name] = {"A": A_avg.cpu(), "B": B_avg.cpu()}
            for k in range(K):
                next_client_states[k][name] = {"A": A_avg.cpu().clone(), "B": B_avg.cpu().clone()}

        elif method == "ffa_lora":
            # A is frozen and identical across clients; aggregate B only
            A_fixed = As[0]
            B_avg = sum(w * B for w, B in zip(weights, Bs))
            global_state[name] = {"A": A_fixed.cpu(), "B": B_avg.cpu()}
            for k in range(K):
                next_client_states[k][name] = {"A": A_fixed.cpu().clone(), "B": B_avg.cpu().clone()}

        elif method == "fedsa_lora":
            # ICLR 2025: share A, keep B strictly local
            A_avg = sum(w * A for w, A in zip(weights, As))
            B_avg = sum(w * B for w, B in zip(weights, Bs))
            global_state[name] = {"A": A_avg.cpu(), "B": B_avg.cpu()}
            for k in range(K):
                next_client_states[k][name] = {"A": A_avg.cpu().clone(), "B": Bs[k].cpu().clone()}

        elif method == "fedex_lora":
            # ACL 2025: exact aggregation by absorbing incremental residual into frozen base weight
            A_avg = sum(w * A for w, A in zip(weights, As))
            B_avg = sum(w * B for w, B in zip(weights, Bs))
            exact_sum = sum(w * (B @ A) for w, B, A in zip(weights, Bs, As))
            residual = exact_sum - (B_avg @ A_avg)
            base_deltas[name] = (lora_scaling * residual).cpu()
            global_state[name] = {"A": A_avg.cpu(), "B": B_avg.cpu()}
            for k in range(K):
                next_client_states[k][name] = {"A": A_avg.cpu().clone(), "B": B_avg.cpu().clone()}

        elif method == "fedspec":
            # Idea 1: Spectral Consensus-Conflict Decomposition
            U, S, Vh = _low_rank_sum_svd(Bs, As, weights, rank)
            # Compute per-direction cross-client spectral consensus c_j in [0, 1]
            # s_{k,j} = (u_j^T B_k) (A_k v_j)
            s_kj = torch.zeros((K, U.shape[1]), device=device, dtype=torch.float32)
            for k in range(K):
                uB = U.T @ Bs[k]        # [r, r]
                Av = As[k] @ Vh.T       # [r, r]
                s_kj[k] = torch.sum(uB * Av, dim=1)  # diag(U^T B_k A_k V)

            w_t = torch.tensor(weights, device=device, dtype=torch.float32).unsqueeze(1)  # [K, 1]
            num = torch.abs(torch.sum(w_t * s_kj, dim=0))
            den = torch.sum(w_t * torch.abs(s_kj), dim=0) + 1e-8
            c = torch.clamp(num / den, 0.0, 1.0)
            c_pow = torch.pow(c, gamma)
            metrics["consensus_scores"][name] = float(c.mean().item())

            # Consensus-weighted global update
            S_cons = S * c_pow
            B_glob, A_glob = _svd_to_BA(U, S_cons, Vh, rank)
            global_state[name] = {"A": A_glob.cpu(), "B": B_glob.cpu()}

            # Each client receives: DeltaW_cons + beta * (DeltaW_k - Proj_cons(DeltaW_k))
            for k in range(K):
                # Proj_cons(DeltaW_k) = U diag(c_pow * s_{k,:}) Vh
                proj_s = c_pow * s_kj[k]
                # DeltaW_k_next = U diag(S_cons - beta * proj_s) Vh + beta * B_k A_k
                B_u = U * (S_cons - beta * proj_s).unsqueeze(0)
                A_v = Vh
                U_k, S_k, Vh_k = _low_rank_sum_svd([B_u, Bs[k]], [A_v, As[k]], [1.0, beta], rank)
                B_next, A_next = _svd_to_BA(U_k, S_k, Vh_k, rank)
                next_client_states[k][name] = {"A": A_next.cpu(), "B": B_next.cpu()}

        elif method == "fedspec_v2":
            # Unified Spectral Consensus-Conflict Interpolation (zero-shrinkage global + adaptive orthogonal personalization)
            U, S, Vh = _low_rank_sum_svd(Bs, As, weights, rank)
            s_kj = torch.zeros((K, U.shape[1]), device=device, dtype=torch.float32)
            for k in range(K):
                uB = U.T @ Bs[k]
                Av = As[k] @ Vh.T
                s_kj[k] = torch.sum(uB * Av, dim=1)

            w_t = torch.tensor(weights, device=device, dtype=torch.float32).unsqueeze(1)
            num = torch.abs(torch.sum(w_t * s_kj, dim=0))
            den = torch.sum(w_t * torch.abs(s_kj), dim=0) + 1e-8
            c = torch.clamp(num / den, 0.0, 1.0)
            c_pow = torch.pow(c, gamma)
            c_mean = float(c_pow.mean().item())
            metrics["consensus_scores"][name] = c_mean

            # Exact unshrunk global update (preserves full magnitude for global generalization)
            B_glob, A_glob = _svd_to_BA(U, S, Vh, rank)
            global_state[name] = {"A": A_glob.cpu(), "B": B_glob.cpu()}

            # Per-client spectral interpolation:
            # Along shared basis U, Vh: c_j * S_j + (1 - c_j) * s_{k,j}
            # Orthogonal complement (DeltaW_k - U diag(s_k) Vh): retained with weight (1 - c_mean) * beta_orth + c_res
            # Specifically: DeltaW_k_next = U diag(c_pow * S + (1 - c_pow) * s_k - orth_w * s_k) Vh + orth_w * DeltaW_k
            orth_w = max(0.25, 1.0 - 0.5 * c_mean)
            for k in range(K):
                coeff_u = c_pow * S + (1.0 - c_pow - orth_w) * s_kj[k]
                B_u = U * coeff_u.unsqueeze(0)
                U_k, S_k, Vh_k = _low_rank_sum_svd([B_u, Bs[k]], [Vh, As[k]], [1.0, orth_w], rank)
                B_next, A_next = _svd_to_BA(U_k, S_k, Vh_k, rank)
                next_client_states[k][name] = {"A": A_next.cpu(), "B": B_next.cpu()}

        elif method == "flora":
            # NeurIPS 2024 FLoRA: exact stacking merged into base weight + fresh LoRA re-init (supports hetero ranks)
            exact_sum = sum(w * (B @ A) for w, B, A in zip(weights, Bs, As))
            base_deltas[name] = (lora_scaling * exact_sum).cpu()
            d_out = Bs[0].shape[0]
            d_in = As[0].shape[1]
            r_max = max(A.shape[0] for A in As)
            A_master = torch.empty((r_max, d_in), device=device, dtype=torch.float32)
            torch.nn.init.kaiming_uniform_(A_master, a=math.sqrt(5))
            B_master = torch.zeros((d_out, r_max), device=device, dtype=torch.float32)
            global_state[name] = {"A": A_master.cpu(), "B": B_master.cpu()}
            for k in range(K):
                rk = As[k].shape[0]
                next_client_states[k][name] = {"A": A_master[:rk, :].cpu().clone(), "B": B_master[:, :rk].cpu().clone()}

        elif method in ("fedspec_joint", "fedspec_energy", "fedspec_conflict", "fedspec_nospec", "fedspec_noorth"):
            # Zero-magic-number FedSpec-LoRA & core ablations
            U, S, Vh = _low_rank_sum_svd(Bs, As, weights, rank)
            # Global model = exact unshrunk top-r SVD
            B_glob, A_glob = _svd_to_BA(U, S, Vh, rank)
            global_state[name] = {"A": A_glob.cpu(), "B": B_glob.cpu()}

            if method == "fedspec_nospec":
                # Pure QR-SVD truncation baseline (c_j = 1, w_orth = 0)
                for k in range(K):
                    next_client_states[k][name] = {"A": A_glob.cpu().clone(), "B": B_glob.cpu().clone()}
                continue

            # Compute signed projections s_{k,j} = (u_j^T B_k)(A_k v_j) and full subspace projection E_par
            r_eff = U.shape[1]
            s_kj = torch.zeros((K, r_eff), device=device, dtype=torch.float32)
            eta_k_list = []
            for k in range(K):
                uB = U.T @ Bs[k]        # [r_eff, r]
                Av = As[k] @ Vh.T       # [r, r_eff]
                P_k = uB @ Av           # [r_eff, r_eff] = U^T DeltaW_k V
                s_kj[k] = torch.diagonal(P_k)
                e_par = float(torch.sum(P_k * P_k).item())
                e_tot = float(_low_rank_frobenius_inner(Bs[k], As[k], Bs[k], As[k]).item())
                eta_k = max(0.0, min(1.0, e_par / (e_tot + 1e-8)))
                eta_k_list.append(eta_k)

            w_t = torch.tensor(weights, device=device, dtype=torch.float32).unsqueeze(1)
            num = torch.abs(torch.sum(w_t * s_kj, dim=0))
            den = torch.sum(w_t * torch.abs(s_kj), dim=0) + 1e-8
            c = torch.clamp(num / den, 0.0, 1.0)
            c_pow = torch.pow(c, gamma)
            c_mean = float(c_pow.mean().item())
            metrics["consensus_scores"][name] = c_mean

            for k in range(K):
                if method == "fedspec_joint":
                    orth_w = max(0.0, min(1.0, 1.0 - c_mean * eta_k_list[k]))
                elif method == "fedspec_energy":
                    orth_w = max(0.0, min(1.0, 1.0 - eta_k_list[k]))
                elif method == "fedspec_conflict":
                    orth_w = max(0.0, min(1.0, 1.0 - c_mean))
                else:  # fedspec_noorth
                    orth_w = 0.0

                coeff_u = c_pow * S + (1.0 - c_pow - orth_w) * s_kj[k]
                B_u = U * coeff_u.unsqueeze(0)
                if orth_w > 1e-6:
                    U_k, S_k, Vh_k = _low_rank_sum_svd([B_u, Bs[k]], [Vh, As[k]], [1.0, orth_w], rank)
                    B_next, A_next = _svd_to_BA(U_k, S_k, Vh_k, rank)
                else:
                    # Pure in-subspace reconstruction (already rank r)
                    abs_c = torch.abs(coeff_u)
                    sgn_c = torch.where(coeff_u >= 0, torch.ones_like(coeff_u), -torch.ones_like(coeff_u))
                    B_next, A_next = _svd_to_BA(U * sgn_c.unsqueeze(0), abs_c, Vh, rank)
                next_client_states[k][name] = {"A": A_next.cpu(), "B": B_next.cpu()}

        elif method == "fedspec_grad":
            # Exact Pseudo-Gradient Spectral Consensus + Zero-Magic-Number Joint Adaptive Orthogonal Residual
            U, S, Vh = _low_rank_sum_svd(Bs, As, weights, rank)
            B_glob, A_glob = _svd_to_BA(U, S, Vh, rank)
            global_state[name] = {"A": A_glob.cpu(), "B": B_glob.cpu()}

            r_eff = U.shape[1]
            s_kj = torch.zeros((K, r_eff), device=device, dtype=torch.float32)
            g_kj = torch.zeros((K, r_eff), device=device, dtype=torch.float32)
            eta_k_list = []

            for k in range(K):
                # Cumulative projection P_k = U^T (B_k A_k) V
                uB = U.T @ Bs[k]
                Av = As[k] @ Vh.T
                P_k = uB @ Av
                s_kj[k] = torch.diagonal(P_k)

                # Per-round pseudo-gradient projection g_{k,j} = u_j^T (B_k A_k - B_k^prev A_k^prev) v_j
                if prev_client_states is not None:
                    B_prev = prev_client_states[k][name]["B"].to(device=device, dtype=torch.float32)
                    A_prev = prev_client_states[k][name]["A"].to(device=device, dtype=torch.float32)
                    P_prev = (U.T @ B_prev) @ (A_prev @ Vh.T)
                    g_kj[k] = s_kj[k] - torch.diagonal(P_prev)
                else:
                    g_kj[k] = s_kj[k]

                # Geometric subspace coverage eta_k = ||U^T DeltaW_k V||_F^2 / ||DeltaW_k||_F^2
                e_par = float(torch.sum(P_k * P_k).item())
                e_tot = float(_low_rank_frobenius_inner(Bs[k], As[k], Bs[k], As[k]).item())
                eta_k_list.append(max(0.0, min(1.0, e_par / (e_tot + 1e-8))))

            # True directional spectral consensus c_j on per-round pseudo-gradients
            w_t = torch.tensor(weights, device=device, dtype=torch.float32).unsqueeze(1)
            num = torch.abs(torch.sum(w_t * g_kj, dim=0))
            den = torch.sum(w_t * torch.abs(g_kj), dim=0) + 1e-8
            c = torch.clamp(num / den, 0.0, 1.0)
            c_pow = torch.pow(c, gamma)
            c_mean = float(c_pow.mean().item())
            metrics["consensus_scores"][name] = c_mean

            for k in range(K):
                orth_w = max(0.0, min(1.0, 1.0 - c_mean * eta_k_list[k]))
                coeff_u = c_pow * S + (1.0 - c_pow - orth_w) * s_kj[k]
                B_u = U * coeff_u.unsqueeze(0)
                if orth_w > 1e-6:
                    U_k, S_k, Vh_k = _low_rank_sum_svd([B_u, Bs[k]], [Vh, As[k]], [1.0, orth_w], rank)
                    B_next, A_next = _svd_to_BA(U_k, S_k, Vh_k, rank)
                else:
                    abs_c = torch.abs(coeff_u)
                    sgn_c = torch.where(coeff_u >= 0, torch.ones_like(coeff_u), -torch.ones_like(coeff_u))
                    B_next, A_next = _svd_to_BA(U * sgn_c.unsqueeze(0), abs_c, Vh, rank)
                next_client_states[k][name] = {"A": A_next.cpu(), "B": B_next.cpu()}

        elif method == "fedspec_var":
            # Exact L2 Spectral Coherence: c_j = (sum p_k s_{k,j})^2 / (sum p_k s_{k,j}^2) = 1 - Var(s) / E[s^2]
            # + Zero-Magic-Number Joint Adaptive Orthogonal Residual: w_{k,orth} = 1 - c_mean * eta_k
            U, S, Vh = _low_rank_sum_svd(Bs, As, weights, rank)
            B_glob, A_glob = _svd_to_BA(U, S, Vh, rank)
            global_state[name] = {"A": A_glob.cpu(), "B": B_glob.cpu()}

            r_eff = U.shape[1]
            s_kj = torch.zeros((K, r_eff), device=device, dtype=torch.float32)
            eta_k_list = []

            for k in range(K):
                uB = U.T @ Bs[k]
                Av = As[k] @ Vh.T
                P_k = uB @ Av
                s_kj[k] = torch.diagonal(P_k)
                e_par = float(torch.sum(P_k * P_k).item())
                e_tot = float(_low_rank_frobenius_inner(Bs[k], As[k], Bs[k], As[k]).item())
                eta_k_list.append(max(0.0, min(1.0, e_par / (e_tot + 1e-8))))

            w_t = torch.tensor(weights, device=device, dtype=torch.float32).unsqueeze(1)
            mean_s = torch.sum(w_t * s_kj, dim=0)
            mean_s2 = torch.sum(w_t * (s_kj ** 2), dim=0) + 1e-8
            c = torch.clamp((mean_s ** 2) / mean_s2, 0.0, 1.0)
            c_pow = torch.pow(c, gamma)
            c_mean = float(c_pow.mean().item())
            metrics["consensus_scores"][name] = c_mean

            for k in range(K):
                orth_w = max(0.0, min(1.0, 1.0 - c_mean * eta_k_list[k]))
                coeff_u = c_pow * S + (1.0 - c_pow - orth_w) * s_kj[k]
                B_u = U * coeff_u.unsqueeze(0)
                if orth_w > 1e-6:
                    U_k, S_k, Vh_k = _low_rank_sum_svd([B_u, Bs[k]], [Vh, As[k]], [1.0, orth_w], rank)
                    B_next, A_next = _svd_to_BA(U_k, S_k, Vh_k, rank)
                else:
                    abs_c = torch.abs(coeff_u)
                    sgn_c = torch.where(coeff_u >= 0, torch.ones_like(coeff_u), -torch.ones_like(coeff_u))
                    B_next, A_next = _svd_to_BA(U * sgn_c.unsqueeze(0), abs_c, Vh, rank)
                next_client_states[k][name] = {"A": A_next.cpu(), "B": B_next.cpu()}

        elif method == "fedspec_final":
            # Unified Zero-Magic-Number FedSpec-LoRA:
            # 1) Layer Spectral Coherence: rho = ||sum p_k DeltaW_k||_F^2 / (sum p_k ||DeltaW_k||_F^2) in [0, 1]
            # 2) Direction Spectral Coherence: c_j = sigma_j^2 / (sum p_k s_{k,j}^2) in [0, 1]
            # 3) Effective per-direction consensus: c_eff_j = rho * c_j
            # 4) Client orthogonal weight: w_{k,orth} = 1 - rho * eta_k
            U, S, Vh = _low_rank_sum_svd(Bs, As, weights, rank)
            B_glob, A_glob = _svd_to_BA(U, S, Vh, rank)
            global_state[name] = {"A": A_glob.cpu(), "B": B_glob.cpu()}

            r_eff = U.shape[1]
            s_kj = torch.zeros((K, r_eff), device=device, dtype=torch.float32)
            eta_k_list = []
            avg_client_e = 0.0

            for k in range(K):
                uB = U.T @ Bs[k]
                Av = As[k] @ Vh.T
                P_k = uB @ Av
                s_kj[k] = torch.diagonal(P_k)
                e_par = float(torch.sum(P_k * P_k).item())
                e_tot = float(_low_rank_frobenius_inner(Bs[k], As[k], Bs[k], As[k]).item())
                avg_client_e += weights[k] * e_tot
                eta_k_list.append(max(0.0, min(1.0, e_par / (e_tot + 1e-8))))

            # Exact aggregated Frobenius energy ||bar{DeltaW}||_F^2 via top-r S^2 (or exact inner product)
            agg_e = float(torch.sum(S * S).item())
            rho = max(0.0, min(1.0, agg_e / (avg_client_e + 1e-8)))

            w_t = torch.tensor(weights, device=device, dtype=torch.float32).unsqueeze(1)
            mean_s = torch.sum(w_t * s_kj, dim=0)
            mean_s2 = torch.sum(w_t * (s_kj ** 2), dim=0) + 1e-8
            c_dir = torch.clamp((mean_s ** 2) / mean_s2, 0.0, 1.0)
            c_eff = rho * torch.pow(c_dir, gamma)
            metrics["consensus_scores"][name] = float(c_eff.mean().item())
            metrics["module_coherence"][name] = rho

            for k in range(K):
                orth_w = max(0.0, min(1.0, 1.0 - rho * eta_k_list[k]))
                coeff_u = c_eff * S + (1.0 - c_eff - orth_w) * s_kj[k]
                B_u = U * coeff_u.unsqueeze(0)
                if orth_w > 1e-6:
                    U_k, S_k, Vh_k = _low_rank_sum_svd([B_u, Bs[k]], [Vh, As[k]], [1.0, orth_w], rank)
                    B_next, A_next = _svd_to_BA(U_k, S_k, Vh_k, rank)
                else:
                    abs_c = torch.abs(coeff_u)
                    sgn_c = torch.where(coeff_u >= 0, torch.ones_like(coeff_u), -torch.ones_like(coeff_u))
                    B_next, A_next = _svd_to_BA(U * sgn_c.unsqueeze(0), abs_c, Vh, rank)
                next_client_states[k][name] = {"A": A_next.cpu(), "B": B_next.cpu()}

        elif method == "fedspec_l2":
            # Scale-Consistent Zero-Magic-Number FedSpec-LoRA (L2 Norm Coherence, supports hetero ranks):
            # 1) Layer L2 Spectral Coherence: rho = ||bar{DeltaW}||_F / sqrt(sum p_k ||DeltaW_k||_F^2) in [0, 1]
            # 2) Direction L2 Spectral Coherence: c_j = sigma_j / sqrt(sum p_k s_{k,j}^2) in [0, 1]
            # 3) Effective per-direction consensus: c_eff_j = rho * c_j
            # 4) Client adaptive orthogonal weight: w_{k,orth} = 1 - rho * sqrt(eta_k)
            r_glob = max(A.shape[0] for A in As)
            U, S, Vh = _low_rank_sum_svd(Bs, As, weights, r_glob)
            B_glob, A_glob = _svd_to_BA(U, S, Vh, r_glob)
            global_state[name] = {"A": A_glob.cpu(), "B": B_glob.cpu()}

            r_eff = U.shape[1]
            s_kj = torch.zeros((K, r_eff), device=device, dtype=torch.float32)
            eta_l2_list = []
            avg_client_e = 0.0

            for k in range(K):
                uB = U.T @ Bs[k]
                Av = As[k] @ Vh.T
                P_k = uB @ Av
                s_kj[k] = torch.diagonal(P_k)
                e_par = float(torch.sum(P_k * P_k).item())
                e_tot = float(_low_rank_frobenius_inner(Bs[k], As[k], Bs[k], As[k]).item())
                avg_client_e += weights[k] * e_tot
                eta_l2_list.append(max(0.0, min(1.0, math.sqrt(e_par / (e_tot + 1e-8)))))

            agg_e = float(torch.sum(S * S).item())
            rho = max(0.0, min(1.0, math.sqrt(agg_e / (avg_client_e + 1e-8))))

            w_t = torch.tensor(weights, device=device, dtype=torch.float32).unsqueeze(1)
            mean_s = torch.abs(torch.sum(w_t * s_kj, dim=0))
            rms_s = torch.sqrt(torch.sum(w_t * (s_kj ** 2), dim=0) + 1e-8)
            c_dir = torch.clamp(mean_s / rms_s, 0.0, 1.0)
            c_eff = rho * torch.pow(c_dir, gamma)
            metrics["consensus_scores"][name] = float(c_eff.mean().item())
            metrics["module_coherence"][name] = rho

            for k in range(K):
                rk = As[k].shape[0]
                orth_w = max(0.0, min(1.0, 1.0 - rho * eta_l2_list[k]))
                coeff_u = c_eff * S + (1.0 - c_eff - orth_w) * s_kj[k]
                B_u = U * coeff_u.unsqueeze(0)
                if orth_w > 1e-6:
                    U_k, S_k, Vh_k = _low_rank_sum_svd([B_u, Bs[k]], [Vh, As[k]], [1.0, orth_w], rk)
                    B_next, A_next = _svd_to_BA(U_k, S_k, Vh_k, rk)
                else:
                    abs_c = torch.abs(coeff_u)[:rk]
                    sgn_c = torch.where(coeff_u[:rk] >= 0, torch.ones_like(abs_c), -torch.ones_like(abs_c))
                    B_next, A_next = _svd_to_BA(U[:, :rk] * sgn_c.unsqueeze(0), abs_c, Vh[:rk, :], rk)
                next_client_states[k][name] = {"A": A_next.cpu(), "B": B_next.cpu()}

        elif method == "fedspec_asym":
            # Scale-Consistent Zero-Magic-Number FedSpec-LoRA + Asymmetric Scale-Preserving Re-Factorization
            r_glob = max(A.shape[0] for A in As)
            U, S, Vh = _low_rank_sum_svd(Bs, As, weights, r_glob)
            # Preserve empirical per-row L2 norm of A across clients (no LR shock!)
            avg_row_norm_a = sum(w * (torch.norm(A, p="fro").item() / math.sqrt(max(A.shape[0], 1))) for w, A in zip(weights, As))
            B_glob, A_glob = _svd_to_BA_asym(U, S, Vh, r_glob, scale_a=avg_row_norm_a)
            global_state[name] = {"A": A_glob.cpu(), "B": B_glob.cpu()}

            r_eff = U.shape[1]
            s_kj = torch.zeros((K, r_eff), device=device, dtype=torch.float32)
            eta_l2_list = []
            avg_client_e = 0.0

            for k in range(K):
                uB = U.T @ Bs[k]
                Av = As[k] @ Vh.T
                P_k = uB @ Av
                s_kj[k] = torch.diagonal(P_k)
                e_par = float(torch.sum(P_k * P_k).item())
                e_tot = float(_low_rank_frobenius_inner(Bs[k], As[k], Bs[k], As[k]).item())
                avg_client_e += weights[k] * e_tot
                eta_l2_list.append(max(0.0, min(1.0, math.sqrt(e_par / (e_tot + 1e-8)))))

            agg_e = float(torch.sum(S * S).item())
            rho = max(0.0, min(1.0, math.sqrt(agg_e / (avg_client_e + 1e-8))))

            w_t = torch.tensor(weights, device=device, dtype=torch.float32).unsqueeze(1)
            mean_s = torch.abs(torch.sum(w_t * s_kj, dim=0))
            rms_s = torch.sqrt(torch.sum(w_t * (s_kj ** 2), dim=0) + 1e-8)
            c_dir = torch.clamp(mean_s / rms_s, 0.0, 1.0)
            c_eff = rho * torch.pow(c_dir, gamma)
            metrics["consensus_scores"][name] = float(c_eff.mean().item())
            metrics["module_coherence"][name] = rho

            for k in range(K):
                rk = As[k].shape[0]
                sa_k = torch.norm(As[k], p="fro").item() / math.sqrt(max(rk, 1))
                orth_w = max(0.0, min(1.0, 1.0 - rho * eta_l2_list[k]))
                coeff_u = c_eff * S + (1.0 - c_eff - orth_w) * s_kj[k]
                B_u = U * coeff_u.unsqueeze(0)
                if orth_w > 1e-6:
                    U_k, S_k, Vh_k = _low_rank_sum_svd([B_u, Bs[k]], [Vh, As[k]], [1.0, orth_w], rk)
                    B_next, A_next = _svd_to_BA_asym(U_k, S_k, Vh_k, rk, scale_a=sa_k)
                else:
                    abs_c = torch.abs(coeff_u)[:rk]
                    sgn_c = torch.where(coeff_u[:rk] >= 0, torch.ones_like(abs_c), -torch.ones_like(abs_c))
                    B_next, A_next = _svd_to_BA_asym(U[:, :rk] * sgn_c.unsqueeze(0), abs_c, Vh[:rk, :], rk, scale_a=sa_k)
                next_client_states[k][name] = {"A": A_next.cpu(), "B": B_next.cpu()}

        elif method == "fedalign":
            # Idea 2: Procrustes Basis Alignment + Similarity-Gated Soft B Aggregation
            if global_ref_state is not None and name in global_ref_state:
                A_ref = global_ref_state[name]["A"].to(device=device, dtype=torch.float32)
            else:
                A_ref = As[0]

            A_aligned = []
            B_aligned = []
            for k in range(K):
                M = A_ref @ As[k].T  # [r, r]
                U_p, _, Vh_p = torch.linalg.svd(M, full_matrices=False)
                R = U_p @ Vh_p  # orthogonal [r, r]
                A_aligned.append(R @ As[k])
                B_aligned.append(Bs[k] @ R.T)

            A_avg = sum(w * A for w, A in zip(weights, A_aligned))
            B_avg = sum(w * B for w, B in zip(weights, B_aligned))
            global_state[name] = {"A": A_avg.cpu(), "B": B_avg.cpu()}

            # Pairwise cosine similarity on aligned B matrices
            B_flat = torch.stack([B.reshape(-1) for B in B_aligned], dim=0)  # [K, d_out*r]
            B_norm = torch.nn.functional.normalize(B_flat, p=2, dim=1, eps=1e-8)
            sim = B_norm @ B_norm.T  # [K, K] in [-1, 1]
            # Mask negative similarities so conflicting clients never mix
            sim_pos = torch.where(sim > 0, sim, torch.full_like(sim, -1e9))
            attn = torch.softmax(temp * sim_pos, dim=1)  # [K, K]

            for k in range(K):
                B_k_next = sum(float(attn[k, j].item()) * B_aligned[j] for j in range(K))
                next_client_states[k][name] = {"A": A_avg.cpu().clone(), "B": B_k_next.cpu()}

        elif method == "fedmod":
            # Idea 3: Conflict-Guided Module & Layer Adaptive Interpolation
            norms = [_low_rank_frobenius_norm(Bs[k], As[k]) for k in range(K)]
            cos_sum = 0.0
            pair_cnt = 0
            for i in range(K):
                for j in range(i + 1, K):
                    denom = (norms[i] * norms[j]).item()
                    if denom > 1e-8:
                        c_ij = _low_rank_frobenius_inner(Bs[i], As[i], Bs[j], As[j]).item() / denom
                    else:
                        c_ij = 1.0
                    cos_sum += c_ij
                    pair_cnt += 1
            rho = max(0.0, min(1.0, cos_sum / max(pair_cnt, 1)))
            alpha_share = rho ** eta
            metrics["module_coherence"][name] = rho

            U_g, S_g, Vh_g = _low_rank_sum_svd(Bs, As, weights, rank)
            B_glob, A_glob = _svd_to_BA(U_g, S_g, Vh_g, rank)
            global_state[name] = {"A": A_glob.cpu(), "B": B_glob.cpu()}

            for k in range(K):
                U_k, S_k, Vh_k = _low_rank_sum_svd(
                    [B_glob, Bs[k]], [A_glob, As[k]], [alpha_share, 1.0 - alpha_share], rank
                )
                B_next, A_next = _svd_to_BA(U_k, S_k, Vh_k, rank)
                next_client_states[k][name] = {"A": A_next.cpu(), "B": B_next.cpu()}

        else:
            raise ValueError(f"Unknown method: {method}")

    return next_client_states, global_state, base_deltas, metrics
