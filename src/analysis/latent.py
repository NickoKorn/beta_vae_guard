import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from src.core_real_final.guarded_trainer import kl_per_sample, lucas_collapse

def reconstruction_r2(x, recon):
    x, recon = np.asarray(x, dtype=np.float64), np.asarray(recon, dtype=np.float64)
    if x.shape != recon.shape or x.ndim != 2:
        raise ValueError("x and recon must be matching samples-by-features matrices")
    sum_squared_error = (x - recon) ** 2
    total_sum_of_squares_per_sample = ((x - x.mean(1, keepdims=True)) ** 2).sum(1)
    total_sum_of_squares_per_feature = ((x - x.mean(0)) ** 2).sum(0)
    ok_s, ok_f = total_sum_of_squares_per_sample > 0, total_sum_of_squares_per_feature > 0
    return dict(r2_sample=float(np.mean(1 - sum_squared_error.sum(1)[ok_s] / total_sum_of_squares_per_sample[ok_s])),
                r2_feature=float(np.mean(1 - sum_squared_error.sum(0)[ok_f] / total_sum_of_squares_per_feature[ok_f])),
                r2_weighted=float(1 - sum_squared_error.sum() / total_sum_of_squares_per_feature.sum()))


def pca_baseline(data, k):

    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import get_scorer

    pca = PCA(n_components=k).fit(np.vstack([data[s]["x"] for s in ("train", "valid", "test")]))
    z_train, z_valid = (pca.transform(data[s]["x"]) for s in ("train", "valid"))
    classifier = LogisticRegression(max_iter=1000).fit(z_train, data["train"]["y"])
    return dict(k=k, explained_variance=float(pca.explained_variance_ratio_.sum()),
                auroc_ovo=float(get_scorer("roc_auc_ovo")(classifier, z_valid, data["valid"]["y"])),
                **reconstruction_r2(data["valid"]["x"], pca.inverse_transform(z_valid)))


def as_array(value):
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if hasattr(value, "toarray"):
        value = value.toarray()
    array = np.asarray(value)
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        raise ValueError("Expected a finite nonempty samples-by-features matrix")
    return array


def measure_preservation(original, embedding, ks=(5, 20), seed=42):
    """Rows must describe exactly the same samples in exactly the same order.

    LCMC is chance-corrected neighborhood overlap (best: 1-k/(n-1)).
    Spearman measures global distance-rank agreement (best: 1).
    Steadiness/cohesiveness measures false/missing cluster structure (best: 1).
    """

    from zadu import ZADU

    original = np.asarray(original, dtype=float)
    embedding = np.asarray(embedding, dtype=float)
    if (original.ndim != 2 or embedding.ndim != 2 or
            len(original) != len(embedding) or min(original.shape) < 1 or
            min(embedding.shape) < 1):
        raise ValueError("Original and embedding must have matching nonempty sample rows")
    if not np.isfinite(original).all() or not np.isfinite(embedding).all():
        raise ValueError("Preservation inputs must be finite")
    if not ks or any(not isinstance(k, int) or not 1 <= k < len(original) for k in ks):
        raise ValueError("Each k must be an integer with 1 <= k < number of samples")
    specs, groups = [], []
    for k in ks:
        specs.append({"id": "lcmc", "params": {"k": k}})
        groups.append(("local", k))
    specs.append({"id": "srho"})
    groups.append(("global", None))
    for k in ks:
        specs.append({"id": "snc", "params": {"k": k, "random_state": seed,
                                                "clustering_strategy": "dbscan"}})
        groups.append(("clustering", k))
    scores = ZADU(specs, original).measure(embedding)
    if len(scores) != len(specs):
        raise RuntimeError("Unexpected ZADU result count")
    report = {"samples": len(original), "embedding": "posterior_mean",
              "original_space": "preprocessed_features", "seed": seed,
              "local": [], "global": [], "clustering": []}
    for spec, (group, k), values in zip(specs, groups, scores):
        values = {key: float(value) for key, value in values.items()}
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError(f"Nonfinite ZADU result for {spec['id']}; inspect degenerate inputs")
        entry = {"metric": spec["id"], "scores": values}
        if k is not None:
            entry["k"] = k
        if group == "local":
            entry["best_possible"] = 1 - k / (len(original) - 1)
        report[group].append(entry)
    return report


def latent_metrics(pipeline, mu):
    """Use Autoencodix's Coverage-Correlation visualizer metrics."""
    import pandas as pd

    frame = pd.DataFrame(as_array(mu))
    metrics = {}
    for key, method in (("total_correlation", "_total_correlation"),
                        ("coverage", "_coverage_calc")):
        compute = getattr(pipeline.visualizer, method, None)
        if not callable(compute):
            raise RuntimeError(f"Autoencodix visualizer lacks {method}; check package version")
        value = float(compute(frame))
        metrics[key] = {"value": value if np.isfinite(value) else None,
                        "status": "ok" if np.isfinite(value) else "undefined",
                        "method": f"autoencodix.visualizer.{method}",
                        "space": "posterior_means", "samples": len(frame),
                        "latent_dimensions": frame.shape[1]}
        if key == "coverage" and not np.isfinite(value):
            metrics[key]["reason"] = "Native coverage needs at least two bins per dimension"
    return metrics


def evaluate_pipeline(pipeline, output, target="CANCER_TYPE_ACRONYM"):
    """Evaluate final held-out predictions and save reports beside the model."""

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = pipeline.result
    logvar = as_array(result.sigmas.get(epoch=-1, split="test"))
    raw_mu = np.asarray(result.mus.get(epoch=-1, split="test"))
    # Autoencodix stores a buffer only if its sum is nonzero (maybe_add in _general_trainer).
    # After total collapse Varix sets every posterior mean to exactly 0, so mu is missing;
    # its true value is the zero matrix of the stored logvar shape.
    mu_all_zero = raw_mu.size == 0
    mu = np.zeros_like(logvar) if mu_all_zero else as_array(raw_mu)
    import torch

    mu_t = torch.as_tensor(mu, dtype=torch.float64)
    kl_samples = kl_per_sample(mu_t, torch.as_tensor(logvar))
    R_j = kl_samples.mean(dim=0)
    v_j = 0.5 * mu_t.var(dim=0, correction=int(len(mu) > 1))
    report = {"split": "test", "mu_all_zero_not_stored_by_autoencodix": bool(mu_all_zero),
              "posterior_collapse": {
                  "kl_per_dimension_nats": R_j.tolist(),
                  "mean_total_kl_nats": float(R_j.sum()),
                  "half_posterior_mean_sample_variance": v_j.tolist(),
              },
              **latent_metrics(pipeline, mu)}
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    # Match test posterior rows to preprocessed input rows by sample ID.
    ids = np.asarray(result.sample_ids.get(epoch=-1, split="test")).astype(str)
    data_ids = np.asarray(result.datasets.test.sample_ids).astype(str)
    if (ids.ndim != 1 or data_ids.ndim != 1 or len(ids) != len(mu) or
            len(set(ids)) != len(ids) or len(set(data_ids)) != len(data_ids) or
            set(ids) != set(data_ids)):
        raise ValueError("Test posterior and input sample IDs must match uniquely")
    positions = {sample: i for i, sample in enumerate(data_ids)}
    original = as_array(result.datasets.test.data)[[positions[sample] for sample in ids]]
    if np.ptp(mu, axis=0).max() == 0:
        # total collapse: all posterior means identical, all latent distances 0
        preservation = {"status": "undefined",
                        "reason": "all test posterior means are identical (total collapse)"}
        report["breaking_points"] = preservation
    else:
        preservation = measure_preservation(original, mu)
        report["breaking_points"] = _json_safe(breaking_point_metrics(mu)[0])
    (output / "preservation.json").write_text(json.dumps(preservation, indent=2, allow_nan=False))
    report["preservation"] = preservation
    # Preserve diagnostics even if the downstream evaluator encounters a problem.
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if target is None:
        report["downstream"] = {"status": "skipped", "reason": "No target annotation"}
    else:
        from sklearn.linear_model import LogisticRegression

        evaluated = pipeline.evaluate(params=[target], split_type="use-split",
                                      ml_model_class=LogisticRegression(max_iter=2000, random_state=42),
                                      metric_class="roc_auc_ovo", reference_methods=[])
        evaluated.embedding_evaluation.to_csv(output / "downstream.csv", index=True)
        report["downstream"] = {"target": target, "metric": "roc_auc_ovo",
                                "estimator": "LogisticRegression", "split": "use-split",
                                "report": "downstream.csv"}
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def quality_over_time(branch, original, sample_ids, *, ks=(5, 20), epsilon=0.01, delta=0.01):
    """TC, coverage and ZADU preservation of the validation posterior means at every exported epoch.
    """
    import pandas as pd
    import torch
    from autoencodix.visualize.visualize import Visualizer

    branch, original = Path(branch), np.asarray(original, dtype=float)
    order = {str(sid): i for i, sid in enumerate(sample_ids)}
    rows = []
    for line in (branch / "posterior_index.jsonl").read_text().splitlines():
        entry = json.loads(line)
        data = np.load(branch / entry["path"], allow_pickle=True)
        ids = [str(sid) for sid in data["valid_ids"]]
        x = original[[order[sid] for sid in ids]]               # inputs in the order of the posteriors
        mu, logvar = data["valid_mu"].astype(float), data["valid_logvar"].astype(float)
        kl = kl_per_sample(torch.as_tensor(mu), torch.as_tensor(logvar))
        active = [j for j in range(mu.shape[1])
                  if j not in lucas_collapse(kl, epsilon=epsilon, delta=delta)["collapsed_dimensions"]]
        # Varix sets mu < 1e-7 to exactly 0: a high share means many tied coordinates, which also
        # affects every distance-based score below (LCMC, steadiness/cohesiveness, Spearman)
        row = dict(epoch_number=entry["epoch_number"], beta=entry.get("beta"), active_axes=len(active),
                   clamped_mu_share=float((mu == 0).mean()))
        for label, columns in (("all", list(range(mu.shape[1]))), ("active", active)):
            frame = pd.DataFrame(mu[:, columns])
            with np.errstate(all="ignore"):
                row[f"tc_{label}"] = (float(Visualizer._total_correlation(frame))
                                      if len(columns) >= 2 else float("nan"))
                row[f"coverage_{label}"] = float(Visualizer._coverage_calc(frame)) if columns else float("nan")
        try:
            report = measure_preservation(x, mu, ks=ks)
        except ValueError as error:                 # e.g. a fully collapsed (constant) embedding
            row["preservation"] = f"undefined: {error}"
            rows.append(row)
            continue
        row["preservation"] = "ok"
        for entry_ in report["local"]:
            row[f"lcmc_k{entry_['k']}"] = entry_["scores"]["lcmc"]
        row["spearman_global"] = report["global"][0]["scores"]["spearman_rho"]
        for entry_ in report["clustering"]:
            row[f"steadiness_k{entry_['k']}"] = entry_["scores"]["steadiness"]
            row[f"cohesiveness_k{entry_['k']}"] = entry_["scores"]["cohesiveness"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("epoch_number").reset_index(drop=True)


def _subsample(z, max_samples, seed=42):
    if max_samples is not None and len(z) > max_samples:
        return z[np.random.default_rng(seed).choice(len(z), size=max_samples, replace=False)]
    return z


def _fit_knn(z_sub, k):
    from sklearn.neighbors import NearestNeighbors
    return NearestNeighbors(n_neighbors=min(k, len(z_sub) - 1) + 1).fit(z_sub).kneighbors(z_sub)


def normalize_point_cloud(points, max_pairs=2000, seed=42):
    """Scale point cloud by its mean pairwise Euclidean distance (scale-invariant TDA)."""
    from scipy.spatial.distance import pdist
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 2:
        return pts.copy(), 1.0
    mean_dist = float(np.mean(pdist(_subsample(pts, max_pairs, seed))))
    return (pts / mean_dist, mean_dist) if np.isfinite(mean_dist) and mean_dist > 1e-12 else (pts.copy(), 0.0)


def diagrams(points, dims=(0, 1, 2), n=500, *, normalize=False, max_edge_length=None):
    """Persistent homology H0/H1/H2 via farthest-point subsampling and GUDHI Rips."""
    from gudhi.subsampling import choose_n_farthest_points
    pts = normalize_point_cloud(points)[0] if normalize else np.asarray(points, dtype=float)
    if n and len(pts) > n:
        pts = np.asarray(choose_n_farthest_points(points=pts, nb_points=n, starting_point=0))
    if max(dims) >= 2 or max_edge_length is not None:
        import gudhi
        cap = float("inf") if max_edge_length is None else float(max_edge_length)
        st = gudhi.RipsComplex(points=pts, max_edge_length=cap).create_simplex_tree(max_dimension=1)
        st.collapse_edges()
        st.expansion(max(dims) + 1)
        st.compute_persistence()
        return {int(d): np.asarray(st.persistence_intervals_in_dimension(int(d)), dtype=np.float64).reshape(-1, 2) for d in dims}
    from gudhi.sklearn.rips_persistence import RipsPersistence
    return dict(zip(dims, RipsPersistence(homology_dimensions=list(dims)).fit_transform([pts])[0]))


def n_long_bars(bars, min_ratio=0.25, max_bars=10):
    """Estimate Betti number: infinite bars plus finite bars before the largest length gap."""
    bars = np.asarray(bars, dtype=np.float64).reshape(-1, 2)
    finite = _finite_bars(bars)
    p = np.sort(finite[:, 1] - finite[:, 0])[::-1][:max_bars]
    long = 0
    if len(p) == 1 or (len(p) > 1 and p[0] > 0):
        k = 1 if len(p) == 1 else int(np.argmin(p[1:] / p[:-1])) + 1
        long = min(k, int((p >= min_ratio * p[0]).sum()))
    return len(bars) - len(finite) + long


# 1. Geometric breaking-point metrics (continuous early warning)
def effective_rank(z, eps=1e-12):
    """Effective rank = exp(Shannon entropy of normalized Cov(Z) eigenvalues)."""
    z = as_array(z).astype(np.float64)
    if len(z) < 2 or z.shape[1] < 1:
        return 0.0
    eigvals = np.maximum(np.linalg.eigvalsh(np.atleast_2d(np.cov(z, rowvar=False))), 0.0)
    total = float(eigvals.sum())
    if total <= eps:
        return 0.0
    p = eigvals[eigvals > eps * total] / total
    return float(np.exp(-np.sum(p * np.log(p))))


def intrinsic_dim_twonn(z, discard_top=0.05, max_samples=2000, seed=42, eps=1e-12):
    """TwoNN intrinsic dimensionality estimator (Facco et al., 2017)."""
    z = _subsample(as_array(z).astype(np.float64), max_samples, seed)
    if len(z) < 5:
        return float("nan")
    dists, _ = _fit_knn(z, 2)
    r1, r2 = dists[:, 1], dists[:, 2]
    valid = (r1 > eps) & (r2 > r1)
    if valid.sum() < 3:
        return 0.0
    mu = np.sort(r2[valid] / r1[valid])
    keep = max(2, int(round((1.0 - discard_top) * len(mu))))
    x = np.log(mu[:keep])
    y = -np.log(1.0 - np.arange(1, keep + 1, dtype=np.float64) / (len(mu) + 1.0))
    denom = float(np.dot(x, x))
    return float(np.dot(x, y) / denom) if denom > eps else 0.0


def local_curvature_and_tangent_stability(z, k=15, tangent_dim=None, max_samples=500, seed=42, *, knn_result=None):
    """Batched local PCA curvature (normal variance ratio) and neighbor tangent alignment."""
    z = as_array(z).astype(np.float64)
    n, d = z.shape
    if n <= 3 or d < 2:
        return {"local_curvature": 0.0, "tangent_stability": 1.0, "tangent_dim": min(d, 1)}
    tdim = max(1, min(d - 1, int(round(effective_rank(z)) if tangent_dim is None else tangent_dim)))
    z_sub, _, nbrs = knn_result if knn_result is not None else ((sub := _subsample(z, max_samples, seed)), *_fit_knn(sub, k))
    patches = z_sub[nbrs[:, 1:]]
    _, svals, vh = np.linalg.svd(patches - patches.mean(axis=1, keepdims=True), full_matrices=False)
    var = svals ** 2
    tot = var.sum(axis=1)
    curv = np.where(tot > 1e-12, var[:, tdim:].sum(axis=1) / np.maximum(tot, 1e-12), 0.0)
    vh_t = vh[:, :tdim, :]
    cos_angles = np.linalg.svd(np.einsum("mid,mjd->mij", vh_t, vh_t[nbrs[:, 1]]), compute_uv=False)
    return {"local_curvature": float(curv.mean()), "tangent_stability": float(np.clip(cos_angles, 0.0, 1.0).mean()), "tangent_dim": tdim}


def high_curvature_points(z, k=15, tangent_dim=1, metric="tangent_angle_deg",
                          top_q=0.90, top_k=None, k_angle=5,
                          min_normal_variance=0.0, cyclic_order=None):
    """Identify per-point local bending hotspots (high-curvature points) in Z.

    Computes for every row of Z (preserving original indices):
      - pca_normal_variance: share of local kNN variance orthogonal to local tangent_dim.
      - tangent_angle_deg: median subspace angle [deg] to the k_angle nearest neighbors.
      - menger_rms (optional): RMS-normalized 3-point Menger curvature along cyclic_order.
    """
    z = as_array(z).astype(np.float64)
    n, d = z.shape
    if n <= 3 or d < 2:
        raise ValueError("Need at least 4 samples and 2 dimensions for curvature estimation")
    tdim = max(1, min(d - 1, int(round(effective_rank(z)) if tangent_dim is None else tangent_dim)))
    _, nbrs = _fit_knn(z, k)
    patches = z[nbrs[:, 1:]]
    _, svals, vh = np.linalg.svd(patches - patches.mean(axis=1, keepdims=True), full_matrices=False)
    var = svals ** 2
    tot = var.sum(axis=1)
    normal_var = np.where(tot > 1e-12, var[:, tdim:].sum(axis=1) / np.maximum(tot, 1e-12), 0.0)

    k_ang = max(1, min(k_angle, nbrs.shape[1] - 1))
    vh_t = vh[:, :tdim, :]
    ang_samples = np.empty((n, k_ang), dtype=np.float64)
    for m_idx in range(k_ang):
        cos_m = np.linalg.svd(np.einsum("mid,mjd->mij", vh_t, vh_t[nbrs[:, m_idx + 1]]), compute_uv=False)
        # Largest principal angle corresponds to smallest singular value
        ang_samples[:, m_idx] = np.degrees(np.arccos(np.clip(cos_m[:, -1], 0.0, 1.0)))
    tangent_angle_deg = np.median(ang_samples, axis=1)

    scores = {
        "pca_normal_variance": normal_var,
        "tangent_angle_deg": tangent_angle_deg,
    }

    if cyclic_order is not None:
        order = np.asarray(cyclic_order, dtype=int)
        if order.shape != (n,):
            raise ValueError("cyclic_order must be a permutation of length len(z)")
        rms = float(np.sqrt(np.mean(np.sum((z - z.mean(axis=0, keepdims=True)) ** 2, axis=1))))
        zn = (z - z.mean(axis=0, keepdims=True)) / max(rms, 1e-12)
        p_prev = zn[np.roll(order, 1)]
        p_curr = zn[order]
        p_next = zn[np.roll(order, -1)]
        u, v, w = p_curr - p_prev, p_next - p_curr, p_next - p_prev
        a = np.linalg.norm(u, axis=1)
        b = np.linalg.norm(v, axis=1)
        c = np.linalg.norm(w, axis=1)
        # Area of triangle in arbitrary dimension via Gram determinant: 0.5*sqrt(|u|^2|v|^2 - (u.v)^2)
        area2 = np.sqrt(np.maximum(0.0, (a * b) ** 2 - np.sum(u * v, axis=1) ** 2))
        denom = a * b * c
        menger_ordered = np.where(denom > 1e-12, 2.0 * area2 / np.maximum(denom, 1e-12), 0.0)
        menger = np.empty(n, dtype=np.float64)
        menger[order] = menger_ordered
        scores["menger_rms"] = menger

    if metric not in scores:
        raise ValueError(f"Unknown metric {metric!r}; available: {sorted(scores)}")
    primary = scores[metric]
    eligible = (normal_var >= min_normal_variance) & np.isfinite(primary)
    if not np.any(eligible):
        return {
            "indices": np.array([], dtype=int),
            "mask": np.zeros(n, dtype=bool),
            "threshold": float("nan"),
            "metric": metric,
            "tangent_dim": tdim,
            "scores": scores,
            "summary": {"mean": float("nan"), "median": float("nan"), "p90": float("nan"), "max": float("nan")},
        }

    elig_idx = np.flatnonzero(eligible)
    elig_vals = primary[elig_idx]
    if top_k is not None:
        k_sel = max(1, min(int(top_k), len(elig_idx)))
        sel_local = np.argsort(elig_vals)[::-1][:k_sel]
        indices = elig_idx[sel_local]
        threshold = float(primary[indices[-1]])
    else:
        threshold = float(np.quantile(elig_vals, top_q))
        sel_idx = elig_idx[elig_vals >= threshold]
        indices = sel_idx[np.argsort(primary[sel_idx])[::-1]]

    mask = np.zeros(n, dtype=bool)
    mask[indices] = True
    return {
        "indices": indices,
        "mask": mask,
        "threshold": threshold,
        "metric": metric,
        "tangent_dim": tdim,
        "scores": scores,
        "summary": {
            "mean": float(np.mean(elig_vals)),
            "median": float(np.median(elig_vals)),
            "p90": float(np.quantile(elig_vals, 0.90)),
            "max": float(np.max(elig_vals)),
        },
    }


def prior_collapse_distance(z, eps=1e-8):
    """Gaussian 2-Wasserstein and Hellinger distance between q(z) and N(0, I)."""
    z = as_array(z).astype(np.float64)
    d = z.shape[1]
    mu = z.mean(axis=0)
    cov = np.atleast_2d(np.cov(z, rowvar=False) if len(z) > 1 else np.zeros((d, d))) + eps * np.eye(d)
    eigvals = np.maximum(np.linalg.eigvalsh(cov), eps)
    w2 = float(np.sqrt(max(0.0, np.dot(mu, mu) + eigvals.sum() + d - 2.0 * np.sqrt(eigvals).sum())))
    avg_cov = 0.5 * (cov + np.eye(d))
    sign_a, logdet_a = np.linalg.slogdet(avg_cov)
    if sign_a <= 0:
        return {"prior_w2": w2, "prior_hellinger": float("nan")}
    log_bc = 0.25 * float(np.log(eigvals).sum()) - 0.5 * logdet_a - 0.125 * float(mu @ np.linalg.solve(avg_cov, mu))
    return {"prior_w2": w2, "prior_hellinger": float(np.sqrt(max(0.0, 1.0 - float(np.clip(np.exp(log_bc), 0.0, 1.0)))))}


def geometric_metrics(z, *, k=15, max_samples=500, seed=42, knn_result=None):
    """Bundle of continuous geometric early-warning metrics on Z."""
    return {
        "effective_rank": effective_rank(z),
        "intrinsic_dim_twonn": intrinsic_dim_twonn(z, seed=seed),
        **local_curvature_and_tangent_stability(z, k=k, max_samples=max_samples, seed=seed, knn_result=knn_result),
        **prior_collapse_distance(z),
    }


# 2. Topological breaking-point metrics (discrete regime transitions)
def _finite_bars(bars):
    arr = np.asarray(bars, dtype=np.float64).reshape(-1, 2)
    return arr[np.isfinite(arr).all(axis=1) & (arr[:, 1] > arr[:, 0])] if arr.size else np.empty((0, 2))


def betti_curve(bars, resolution=100):
    """Betti curve over a uniform filtration grid via GUDHI BettiCurve."""
    from gudhi.representations import BettiCurve
    finite = _finite_bars(bars)
    return np.asarray(BettiCurve(resolution=resolution).fit_transform([finite])[0], dtype=np.float64) if len(finite) else np.zeros(resolution)


def landscape_lp_norm(bars, p=2, num_landscapes=5, resolution=100):
    """L_p norm of persistence landscapes (default L_2) for one homology dimension."""
    from gudhi.representations import Landscape
    finite = _finite_bars(bars)
    if not len(finite):
        return 0.0
    land = np.asarray(Landscape(num_landscapes=num_landscapes, resolution=resolution).fit_transform([finite])[0], dtype=np.float64)
    span = float(finite[:, 1].max() - finite[:, 0].min())
    dx = span / max(resolution - 1, 1) if span > 0 else 1.0
    return float((np.sum(np.abs(land) ** p) * dx) ** (1.0 / p))


def persistence_entropy(bars):
    """Shannon entropy of normalized bar lifetimes (death - birth)."""
    finite = _finite_bars(bars)
    life = finite[:, 1] - finite[:, 0] if len(finite) else np.empty(0)
    total = float(life.sum())
    if total <= 1e-12:
        return 0.0
    p = life[life > 1e-12 * total] / total
    return float(-np.sum(p * np.log(p)))


def diagram_drift(dgm_a, dgm_b, p=2, max_bars=128):
    """Bottleneck and p-Wasserstein distance between two persistence diagrams."""
    import gudhi
    from scipy.optimize import linear_sum_assignment
    a, b = _finite_bars(dgm_a), _finite_bars(dgm_b)
    if not len(a) and not len(b):
        return {"bottleneck": 0.0, f"wasserstein_{p}": 0.0}
    bn = float(gudhi.bottleneck_distance(a, b))
    tail = 0.0
    trimmed = []
    for arr in (a, b):
        if max_bars is not None and len(arr) > max_bars:
            life = arr[:, 1] - arr[:, 0]
            order = np.argpartition(life, -max_bars)
            tail += float(np.sum((0.5 * life[order[:-max_bars]]) ** p))
            arr = arr[order[-max_bars:]]
        trimmed.append(arr)
    a, b = trimmed
    na, nb = len(a), len(b)
    cost = np.zeros((na + nb, na + nb), dtype=np.float64)
    if na and nb:
        cost[:na, :nb] = np.abs(a[:, None, :] - b[None, :, :]).max(axis=2) ** p
    if na:
        cost[:na, nb:] = (0.5 * (a[:, 1] - a[:, 0]))[:, None] ** p
    if nb:
        cost[na:, :nb] = (0.5 * (b[:, 1] - b[:, 0]))[None, :] ** p
    r, c = linear_sum_assignment(cost)
    return {"bottleneck": bn, f"wasserstein_{p}": float((cost[r, c].sum() + tail) ** (1.0 / p))}


def collapse_index(dgms):
    """Combined early-warning Collapse Index tracking H1/H2 persistence vs. H0."""
    life = lambda bars: float(np.sum(fb[:, 1] - fb[:, 0])) if len(fb := _finite_bars(bars)) else 0.0
    h0_life = life(dgms.get(0, []))
    higher_life = sum(life(dgms[d]) for d in (1, 2) if d in dgms)
    higher_betti = sum(int(n_long_bars(dgms[d])) for d in (1, 2) if d in dgms)
    return {"collapse_index": float(higher_life / (h0_life + higher_life + 1e-12)),
            "higher_betti_sum": higher_betti, "higher_persistence_total": float(higher_life)}


@lru_cache(maxsize=64)
def gaussian_null_reference(n_ref, d, dims=(0, 1), normalize=True, seed=42):
    """Cached N(0, I) null-reference landscape L2 and persistence entropy for beta-sweeps."""
    dgms = diagrams(np.random.default_rng(seed).standard_normal((n_ref, d)), dims=dims, n=n_ref, normalize=normalize)
    return {
        "landscape_l2": {int(k): landscape_lp_norm(dgms[k], p=2) for k in dims},
        "persistence_entropy": {int(k): persistence_entropy(dgms[k]) for k in dims},
    }


def topological_metrics(z, *, dims=(0, 1), n=400, normalize=True, prev_diagrams=None, null_ref=True,
                        max_drift_bars=128, seed=42):
    """Scale-normalized TDA metrics (Betti, landscape L2, entropy, drift, CI, cached N(0,I) null)."""
    z = as_array(z).astype(np.float64)
    z_proc, mean_dist = normalize_point_cloud(z, seed=seed) if normalize else (z, 1.0)
    dgms = diagrams(z_proc, dims=dims, n=n, normalize=False)
    out = {
        "mean_pairwise_dist": mean_dist, "normalized": bool(normalize),
        "betti": {int(d): int(n_long_bars(dgms[d])) for d in dims},
        "landscape_l2": {int(d): landscape_lp_norm(dgms[d], p=2) for d in dims},
        "persistence_entropy": {int(d): persistence_entropy(dgms[d]) for d in dims},
        **collapse_index(dgms),
    }
    if prev_diagrams is not None:
        out["drift"] = {int(d): diagram_drift(dgms[d], prev_diagrams.get(d, []), p=2, max_bars=max_drift_bars) for d in dims}
    if null_ref:
        null = gaussian_null_reference(min(len(z_proc), n) if n else len(z_proc), z.shape[1], tuple(map(int, dims)), bool(normalize), seed)
        out["gaussian_null"] = {k: dict(v) for k, v in null.items()}
        out["landscape_l2_over_null"] = {int(d): float(out["landscape_l2"][int(d)] / (null["landscape_l2"][int(d)] + 1e-12)) for d in dims}
    return out, dgms


# 3. Metric & distance metrics (pattern separability & manifold tearing)
def geodesic_euclidean_stress(z, k=15, max_samples=500, seed=42, *, knn_result=None):
    """Compare k-NN geodesic distances against Euclidean distances to detect manifold tearing."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path
    from scipy.spatial.distance import pdist, squareform
    from scipy.stats import spearmanr

    z_sub, dists, nbrs = knn_result if knn_result is not None else ((sub := _subsample(as_array(z).astype(np.float64), max_samples, seed)), *_fit_knn(sub, k)) if len(z) >= 4 else (as_array(z), None, None)
    m = len(z_sub)
    if m < 4:
        return {"geodesic_stress": 0.0, "geodesic_euclidean_spearman": 1.0, "connected_pair_share": 1.0}
    rows = np.repeat(np.arange(m), nbrs.shape[1] - 1)
    graph = csr_matrix((dists[:, 1:].ravel(), (rows, nbrs[:, 1:].ravel())), shape=(m, m))
    geo = shortest_path(graph.maximum(graph.T), directed=False)
    iu = np.triu_indices(m, k=1)
    g, e = geo[iu], squareform(pdist(z_sub))[iu]
    ok = np.isfinite(g) & (e > 1e-12)
    share = float(ok.mean()) if len(g) else 1.0
    if ok.sum() < 3:
        return {"geodesic_stress": float("nan"), "geodesic_euclidean_spearman": float("nan"), "connected_pair_share": share}
    rho = float(spearmanr(g[ok], e[ok]).statistic)
    return {"geodesic_stress": float(np.mean(np.abs(g[ok] - e[ok]) / e[ok])),
            "geodesic_euclidean_spearman": rho if np.isfinite(rho) else 0.0, "connected_pair_share": share}


def step_jump_distances(z, eps=1e-6):
    """Euclidean and Mahalanobis step-to-step jump distances ||z_{t+1} - z_t||."""
    z = as_array(z).astype(np.float64)
    if len(z) < 2:
        return {"euclid_jump_mean": 0.0, "euclid_jump_p95": 0.0, "mahalanobis_jump_mean": 0.0, "mahalanobis_jump_p95": 0.0}
    diffs = np.diff(z, axis=0)
    euclid = np.linalg.norm(diffs, axis=1)
    inv_cov = np.linalg.pinv(np.atleast_2d(np.cov(z, rowvar=False)) + eps * np.eye(z.shape[1]))
    mahal = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", diffs, inv_cov, diffs)))
    return {"euclid_jump_mean": float(euclid.mean()), "euclid_jump_p95": float(np.percentile(euclid, 95)),
            "mahalanobis_jump_mean": float(mahal.mean()), "mahalanobis_jump_p95": float(np.percentile(mahal, 95))}


def cosine_directional_stability(z, max_samples=500, seed=42, eps=1e-12):
    """Scale-invariant angular stability: pairwise and consecutive step cosine distance."""
    from scipy.spatial.distance import pdist
    z = as_array(z).astype(np.float64)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    valid = norms[:, 0] > eps
    if valid.sum() < 2:
        return {"pairwise_cosine_dist_mean": 0.0, "step_cosine_dist_mean": 0.0, "nonzero_norm_share": float(valid.mean())}
    z_unit = z[valid] / norms[valid]
    return {
        "pairwise_cosine_dist_mean": float(np.mean(pdist(_subsample(z_unit, max_samples, seed), metric="cosine"))),
        "step_cosine_dist_mean": float(np.mean(1.0 - np.sum(z_unit[:-1] * z_unit[1:], axis=1))),
        "nonzero_norm_share": float(valid.mean()),
    }


def metric_and_distance_metrics(z, *, k=15, max_samples=500, seed=42, knn_result=None):
    """Bundle of distance, tearing, jump, and directional stability metrics on Z."""
    return {
        **geodesic_euclidean_stress(z, k=k, max_samples=max_samples, seed=seed, knn_result=knn_result),
        **step_jump_distances(z),
        **cosine_directional_stability(z, max_samples=max_samples, seed=seed),
    }


_BP_GROUPS = ("geometry", "topology", "metric", "graph")


def graph_community_and_interpolation_metrics(z, *, k=15, max_samples=400, seed=42, knn_result=None, return_details=False):
    """Unsupervised k-NN graph communities (Louvain Q, conductance) & interpolation vertices (betweenness, P_i, Forman-Ricci)."""
    import networkx as nx

    if knn_result is not None:
        z_sub, dists, nbrs = knn_result
    else:
        z_sub = _subsample(as_array(z).astype(np.float64), max_samples, seed)
        if len(z_sub) < 6:
            empty = {
                "modularity_q": 0.0, "n_communities": 1, "mean_conductance": 1.0, "max_conductance": 1.0,
                "betweenness_p90": 0.0, "betweenness_gini": 0.0, "participation_mean": 0.0,
                "connector_share": 0.0, "ricci_neg_share": 0.0, "ricci_p10": 0.0, "ricci_mean": 0.0,
            }
            return (empty, {}) if return_details else empty
        dists, nbrs = _fit_knn(z_sub, k)

    m, k_eff = len(z_sub), nbrs.shape[1] - 1
    if m < 6:
        empty = {
            "modularity_q": 0.0, "n_communities": 1, "mean_conductance": 1.0, "max_conductance": 1.0,
            "betweenness_p90": 0.0, "betweenness_gini": 0.0, "participation_mean": 0.0,
            "connector_share": 0.0, "ricci_neg_share": 0.0, "ricci_p10": 0.0, "ricci_mean": 0.0,
        }
        return (empty, {}) if return_details else empty

    sigma = float(np.median(dists[:, -1])) + 1e-12
    G = nx.Graph()
    G.add_nodes_from(range(m))
    for i in range(m):
        for idx_j in range(1, k_eff + 1):
            j = int(nbrs[i, idx_j])
            w = float(np.exp(-((float(dists[i, idx_j]) / sigma) ** 2)))
            if G.has_edge(i, j):
                if w > G[i][j]["weight"]:
                    G[i][j]["weight"] = w
            else:
                G.add_edge(i, j, weight=w)

    # 1. Louvain communities & Modularity Q (Blondel et al. 2008)
    comms = nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=seed)
    mod_q = float(nx.community.modularity(G, comms, weight="weight"))
    comm_id = np.zeros(m, dtype=int)
    for cid, nodes in enumerate(comms):
        for u in nodes:
            comm_id[u] = cid

    # 2. Community conductance phi(S) (von Luxburg 2007; Leskovec et al. 2009)
    conds = []
    for nodes in comms:
        if 5 <= len(nodes) < m:
            try:
                c_val = float(nx.cuts.conductance(G, nodes, weight="weight"))
                if np.isfinite(c_val):
                    conds.append(c_val)
            except ZeroDivisionError:
                pass
    mean_cond = float(np.mean(conds)) if conds else 1.0
    max_cond = float(np.max(conds)) if conds else 1.0

    # 3. Betweenness centrality & Gini concentration (Brandes 2001)
    btw_dict = nx.betweenness_centrality(G, normalized=True)
    btw = np.array([btw_dict[i] for i in range(m)], dtype=np.float64)
    btw_p90 = float(np.percentile(btw, 90))
    s_btw = np.sort(btw)
    btw_gini = float((2.0 * np.sum(np.arange(1, m + 1) * s_btw) / (m * s_btw.sum())) - (m + 1) / m) if s_btw.sum() > 1e-12 else 0.0

    # 4. Participation coefficient P_i (Guimera & Amaral 2005)
    part = np.zeros(m, dtype=np.float64)
    adj_sets = {u: set(G.neighbors(u)) for u in range(m)}
    for u in range(m):
        nbrs_u = adj_sets[u]
        deg_u = len(nbrs_u)
        if deg_u == 0:
            continue
        counts = {}
        for v in nbrs_u:
            c = comm_id[v]
            counts[c] = counts.get(c, 0) + 1
        part[u] = 1.0 - sum((cnt / deg_u) ** 2 for cnt in counts.values())

    # 5. Normalized Augmented Forman-Ricci curvature (Forman 2003; Samal et al. 2018)
    ricci_vals = []
    neg_edges = []
    for u, v in G.edges():
        tri = len(adj_sets[u].intersection(adj_sets[v]))
        deg_sum = len(adj_sets[u]) + len(adj_sets[v])
        f_norm = (4.0 - deg_sum + 3.0 * tri) / max(deg_sum, 1)
        ricci_vals.append(f_norm)
        if f_norm < 0.0:
            neg_edges.append((u, v, f_norm))
    ricci_arr = np.asarray(ricci_vals, dtype=np.float64) if ricci_vals else np.array([0.0])

    summary = {
        "modularity_q": mod_q,
        "n_communities": int(len(comms)),
        "mean_conductance": mean_cond,
        "max_conductance": max_cond,
        "betweenness_p90": btw_p90,
        "betweenness_gini": btw_gini,
        "participation_mean": float(np.mean(part)),
        "connector_share": float(np.mean(part > 0.30)),
        "ricci_neg_share": float(np.mean(ricci_arr < 0.0)),
        "ricci_p10": float(np.percentile(ricci_arr, 10)),
        "ricci_mean": float(np.mean(ricci_arr)),
    }
    if return_details:
        return summary, {"comm_id": comm_id, "betweenness": btw, "participation": part, "neg_edges": neg_edges}
    return summary


def graph_branch_metrics(z, *, k=15, max_samples=400, jaccard_thresh=0.25, seed=42, knn_result=None, return_indices=False):
    """Graph-to-topology branch, community, and interpolation-vertex detector on the k-NN graph of Z."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, laplacian
    from scipy.sparse.linalg import eigsh

    if knn_result is not None:
        z_sub, dists, nbrs = knn_result
    else:
        z_sub = _subsample(as_array(z).astype(np.float64), max_samples, seed)
        if len(z_sub) < 6:
            res = {"fiedler_lambda2": 0.0, "eigengap_k": 1, "bridge_edge_share": 0.0,
                   "n_bridge_vertices": 0, "branch_3plus_share": 0.0, "bridge_h0_over_null": float("nan"),
                   "modularity_q": 0.0, "n_communities": 1, "mean_conductance": 1.0, "max_conductance": 1.0,
                   "betweenness_p90": 0.0, "betweenness_gini": 0.0, "participation_mean": 0.0,
                   "connector_share": 0.0, "ricci_neg_share": 0.0, "ricci_p10": 0.0, "ricci_mean": 0.0}
            return (res, np.array([], dtype=int), np.array([], dtype=int)) if return_indices else res
        dists, nbrs = _fit_knn(z_sub, k)

    m, k_eff = len(z_sub), nbrs.shape[1] - 1
    if m < 6:
        res = {"fiedler_lambda2": 0.0, "eigengap_k": 1, "bridge_edge_share": 0.0,
               "n_bridge_vertices": 0, "branch_3plus_share": 0.0, "bridge_h0_over_null": float("nan"),
               "modularity_q": 0.0, "n_communities": 1, "mean_conductance": 1.0, "max_conductance": 1.0,
               "betweenness_p90": 0.0, "betweenness_gini": 0.0, "participation_mean": 0.0,
               "connector_share": 0.0, "ricci_neg_share": 0.0, "ricci_p10": 0.0, "ricci_mean": 0.0}
        return (res, np.array([], dtype=int), np.array([], dtype=int)) if return_indices else res

    rows = np.repeat(np.arange(m), k_eff)
    cols = nbrs[:, 1:].ravel()
    sigma = float(np.median(dists[:, 1:])) + 1e-12
    w = np.exp(-(dists[:, 1:].ravel() ** 2) / (2.0 * sigma * sigma))
    A = csr_matrix((w, (rows, cols)), shape=(m, m))
    A = A.maximum(A.T)
    A_bin = (A > 0).astype(np.float64)

    # 1a. Spectral Fiedler value lambda2 & eigengap cluster cardinality
    L = laplacian(A, normed=True)
    if m <= 600:
        evals = np.sort(np.maximum(np.linalg.eigvalsh(L.toarray()), 0.0))[: min(8, m)]
    else:
        evals = np.sort(np.maximum(np.real(eigsh(L, k=min(8, m - 2), which="SM", return_eigenvectors=False)), 0.0))
    lambda2 = float(evals[1])
    eigengap_k = int(np.argmax(np.diff(evals[: min(7, len(evals))])) + 1)

    # 1b. Jaccard neighborhood overlap -> bridge edges & bridge vertices
    inter = (A_bin @ A_bin).multiply(A_bin)
    deg = np.asarray(A_bin.sum(axis=1)).ravel()
    coo = A_bin.tocoo()
    upper = coo.row < coo.col
    r, c = coo.row[upper], coo.col[upper]
    shared = np.asarray(inter[r, c]).ravel()
    jacc = shared / np.maximum(deg[r] + deg[c] - shared, 1.0)
    bmask = jacc < jaccard_thresh
    bridge_share = float(bmask.mean()) if len(jacc) else 0.0
    bridge_verts = np.unique(np.concatenate([r[bmask], c[bmask]])) if bmask.any() else np.array([], dtype=int)

    # 2a. Local homology on bridge vertices: shell (p8, p25] components >= 3 => true bifurcation
    branch_verts = []
    if len(bridge_verts):
        d_full = np.linalg.norm(z_sub[bridge_verts, None, :] - z_sub[None, :, :], axis=2)
        for i_b, v in enumerate(bridge_verts):
            ds = d_full[i_b]
            r1, r2 = np.percentile(ds, 8), np.percentile(ds, 25)
            shell = np.where((ds > r1) & (ds <= r2))[0]
            if len(shell) >= 6 and connected_components(A_bin[shell][:, shell], directed=False)[0] >= 3:
                branch_verts.append(int(v))
    branch_verts = np.asarray(branch_verts, dtype=int)
    branch_3plus_share = float(len(branch_verts) / max(len(bridge_verts), 1))

    # 2b. Targeted H0 on bridge vertices
    bridge_h0 = float("nan")
    if len(bridge_verts) >= 20:
        tb, _ = topological_metrics(z_sub[bridge_verts], dims=(0,), n=min(200, len(bridge_verts)),
                                    normalize=True, null_ref=True, seed=seed)
        bridge_h0 = tb["landscape_l2_over_null"][0]

    # 3. Unsupervised communities (Modularity Q, Conductance) & interpolation vertices (Betweenness, P_i, Forman-Ricci)
    comm_interp = graph_community_and_interpolation_metrics(
        z_sub, k=k, max_samples=m, seed=seed, knn_result=(z_sub, dists, nbrs),
    )

    res = {
        "fiedler_lambda2": lambda2,
        "eigengap_k": eigengap_k,
        "bridge_edge_share": bridge_share,
        "n_bridge_vertices": int(len(bridge_verts)),
        "branch_3plus_share": branch_3plus_share,
        "bridge_h0_over_null": bridge_h0,
        **comm_interp,
    }
    return (res, bridge_verts, branch_verts) if return_indices else res


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _flatten_dict(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}_{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out


def breaking_point_metrics(z, *, groups=_BP_GROUPS, dims=(0, 1), k=15, n_tda=400,
                           normalize_tda=True, prev_diagrams=None, null_ref=True, seed=42):
    """Master pipeline calling selected metric-family pipelines (geometry, topology, metric, graph) on Z."""
    wanted = set(groups)
    unknown = wanted - set(_BP_GROUPS)
    if unknown:
        raise ValueError(f"Unknown metric groups: {sorted(unknown)}; expected subset of {_BP_GROUPS}")
    z = as_array(z).astype(np.float64)
    knn = None
    if wanted & {"geometry", "metric", "graph"}:
        z_sub = _subsample(z, n_tda, seed)
        knn = (z_sub, *_fit_knn(z_sub, k)) if len(z_sub) >= 4 else None
    report, dgms = {}, None
    if "geometry" in wanted:
        report["geometry"] = geometric_metrics(z, k=k, max_samples=n_tda, seed=seed, knn_result=knn)
    if "topology" in wanted:
        report["topology"], dgms = topological_metrics(
            z, dims=dims, n=n_tda, normalize=normalize_tda,
            prev_diagrams=prev_diagrams, null_ref=null_ref, seed=seed,
        )
    if "metric" in wanted:
        report["metric"] = metric_and_distance_metrics(z, k=k, max_samples=n_tda, seed=seed, knn_result=knn)
    if "graph" in wanted:
        report["graph"] = graph_branch_metrics(z, k=k, max_samples=n_tda, seed=seed, knn_result=knn)
    return report, dgms


def breaking_points_over_time(branch, *, groups=_BP_GROUPS, dims=(0, 1), k=15, n_tda=400,
                              normalize_tda=True, null_ref=True, seed=42):
    """Run breaking_point_metrics across every exported epoch in a branch (analogous to quality_over_time)."""
    import pandas as pd

    branch = Path(branch)
    entries = sorted(
        (json.loads(line) for line in (branch / "posterior_index.jsonl").read_text().splitlines() if line.strip()),
        key=lambda e: e["epoch_number"],
    )
    rows, prev_dgms = [], None
    for entry in entries:
        mu = np.load(branch / entry["path"], allow_pickle=True)["valid_mu"].astype(np.float64)
        row = {"epoch_number": entry["epoch_number"], "beta": entry.get("beta")}
        if mu.size == 0 or np.ptp(mu, axis=0).max() == 0:
            row["status"] = "collapsed"
            prev_dgms = None
        else:
            rep, prev_dgms = breaking_point_metrics(
                mu, groups=groups, dims=dims, k=k, n_tda=n_tda,
                normalize_tda=normalize_tda, prev_diagrams=prev_dgms, null_ref=null_ref, seed=seed,
            )
            row["status"] = "ok"
            row.update(_flatten_dict(rep))
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_structure_groups(z, *, x=None, k=15, n_tda=350, prev_diagrams=None, null_ref=True, seed=42):
    """Unified snapshot procedure: identify bridges/groups via graph, target with topology/geometry + 10% bridge ablation."""
    from scipy.sparse import csr_matrix

    z = as_array(z).astype(np.float64)
    if z.size == 0 or np.ptp(z) < 1e-8:
        return {"collapsed": True}, None

    rep, dgms = breaking_point_metrics(
        z, groups=_BP_GROUPS, dims=(0, 1), k=k, n_tda=n_tda,
        prev_diagrams=prev_diagrams, null_ref=null_ref, seed=seed,
    )
    flat = {"collapsed": False, **_flatten_dict(rep)}

    # Causal 10% bridge vs. random vertex ablation on the same subsample
    z_sub = _subsample(z, n_tda, seed)
    if len(z_sub) >= k + 12:
        m = len(z_sub)
        _, nbrs = _fit_knn(z_sub, k)
        A = csr_matrix((np.ones(m * k), (np.repeat(np.arange(m), k), nbrs[:, 1:].ravel())), shape=(m, m))
        A = ((A + A.T) > 0).astype(np.float64)
        inter = (A @ A).multiply(A)
        deg = np.asarray(A.sum(axis=1)).ravel()
        bscore = np.array([
            1.0 - float((np.asarray(inter[i, A[i].indices].todense()).ravel() /
                         np.maximum(deg[i] + deg[A[i].indices] - np.asarray(inter[i, A[i].indices].todense()).ravel(), 1.0)).mean())
            if len(A[i].indices) else 0.0
            for i in range(m)
        ])
        n_drop = max(6, int(0.10 * m))
        drop_br = np.argsort(bscore)[-n_drop:]
        drop_ra = np.random.default_rng(seed).choice(m, size=n_drop, replace=False)
        base_st = flat["metric_geodesic_stress"]
        st_br = geodesic_euclidean_stress(z_sub[np.setdiff1d(np.arange(m), drop_br)], k=k, max_samples=m, seed=seed)["geodesic_stress"]
        st_ra = geodesic_euclidean_stress(z_sub[np.setdiff1d(np.arange(m), drop_ra)], k=k, max_samples=m, seed=seed)["geodesic_stress"]
        flat["ablation_delta_stress_bridge"] = float(st_br - base_st)
        flat["ablation_delta_stress_excess"] = float((st_br - base_st) - (st_ra - base_st))

    if x is not None:
        idx = np.random.default_rng(seed).choice(len(z), size=min(n_tda, len(z)), replace=False)
        try:
            pres = measure_preservation(as_array(x)[idx], z[idx], ks=(k,))
            flat["zadu_lcmc"] = float(pres["local"][0]["scores"]["lcmc"])
            flat["zadu_steadiness"] = float(pres["clustering"][0]["scores"]["steadiness"])
            flat["zadu_cohesiveness"] = float(pres["clustering"][0]["scores"]["cohesiveness"])
        except Exception:
            pass
    return flat, dgms


def running_peak_drawdown(values):
    """Relative drop from the running maximum in [0, 1]; immune to initial denoising rises."""
    arr = np.asarray(values, dtype=np.float64)
    peak = np.maximum.accumulate(np.maximum(np.nan_to_num(arr, nan=0.0), 0.0))
    return np.where(peak > 1e-12, np.clip((peak - arr) / peak, 0.0, 1.0), 0.0)


def detect_breaking_points(df_sweep, beta_col="beta"):
    """Detect the 3 canonical breaking points (BP1 geometry, BP2 bridges/groups/topology, BP3 macro) from a beta-sweep DataFrame."""
    df = df_sweep.sort_values(beta_col).reset_index(drop=True)
    betas = df[beta_col].to_numpy()

    def best_step(candidates):
        best = None
        for col, view, mode in candidates:
            if col not in df.columns:
                continue
            v = df[col].astype(float).to_numpy()
            ok = np.isfinite(v)
            if ok.sum() < 3:
                continue
            vv, bb = v[ok], betas[ok]
            if mode == "peak":
                idx = int(np.argmax(vv))
                med = float(np.median(vv))
                score = float(max(vv[idx] - med, 0.0) / (vv[idx] + 1e-12))
                loc = f"{bb[idx]:g}"
                detail = f"med {med:.3f} -> peak {vv[idx]:.3f}"
            else:
                diffs = np.diff(vv)
                step = -diffs if mode == "drop" else np.abs(diffs)
                idx = int(np.argmax(step))
                tot = float(np.abs(diffs).sum()) + 1e-12
                score = float(max(step[idx], 0.0) / tot)
                loc = f"{bb[idx]:g}->{bb[idx + 1]:g}"
                detail = f"{vv[idx]:.3f} -> {vv[idx + 1]:.3f}"
            cand = {"metric": col, "view": view, "beta_bp": loc, "strength": round(score, 3), "change": detail}
            if best is None or cand["strength"] > best["strength"]:
                best = cand
        return best or {"metric": "none", "view": "-", "beta_bp": "-", "strength": 0.0, "change": "-"}

    return {
        "BP1_geometry_warning": best_step([
            ("geometry_effective_rank", "Geometrie", "drop"),
            ("active_axes", "Geometrie/Lucas", "drop"),
            ("graph_bridge_edge_share", "Graph", "drop"),
        ]),
        "BP2_structure_bridges_topo": best_step([
            ("graph_modularity_q", "Graph-Communities", "drop"),
            ("topology_landscape_l2_over_null_1", "Topologie (H1)", "drop"),
            ("ablation_delta_stress_excess", "Graph-Ablation", "drop"),
            ("graph_branch_3plus_share", "Graph->Topologie", "drop"),
            ("topology_drift_1_wasserstein_2", "Topologie (H1-Drift)", "peak"),
        ]),
        "BP3_macro_collapse": best_step([
            ("zadu_steadiness", "ZADU", "drop"),
            ("zadu_lcmc", "ZADU", "drop"),
            ("r2_weighted", "Recon", "drop"),
            ("topology_drift_0_wasserstein_2", "Topologie (H0-Drift)", "peak"),
        ]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", type=Path, help="Locally saved Autoencodix pipeline")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--target", default="CANCER_TYPE_ACRONYM")
    parser.add_argument("--no-downstream", action="store_true")
    args = parser.parse_args()

    import autoencodix as acx

    pipeline = acx.Varix.load(str(args.pipeline))
    evaluate_pipeline(pipeline, args.output or args.pipeline.parent,
                      target=None if args.no_downstream else args.target)


if __name__ == "__main__":
    main()
