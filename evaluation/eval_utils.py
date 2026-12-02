"""
eval_utils.py
=============
Helper functions for evaluating EpiHydra clocks:
  - single clock      : 01_EvalSingleClock.ipynb
  - multi clock       : 02_EvalMultiClock.ipynb
  - missing features  : 03_MissingFeatures.ipynb

The EpiHydra model is a MethylGPT backbone (LoRA-adapted) with one attention
pooling head per clock. The base checkpoint (`best_model.pt`) carries the head
trained on chronological age ('age'). Other clocks (e.g. 'phenoage_age') are
separate heads saved as `best_head_<clock>.pt` in a multi-clock run folder.

Layout
------
  1. Paths, clocks & scalers
  2. Checkpoint loading
  3. Model construction
  4. Inference
  5. Metrics (one core function, everything else builds on it)
  6. Plotting
"""

import pickle
from pathlib import Path
import time
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from peft import LoraConfig, get_peft_model
from scipy.stats import pearsonr
from sklearn.metrics import r2_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats


from epihydra import AgePredictor, MultiClockPredictor, load_backbone, LinearProbeHead

DEFAULT_CLOCK = "age"
CKPT_NAME     = "best_model.pt"
LORA_TARGETS  = ["Wqkv", "out_proj", "linear1", "linear2"]
PAD_VALUE     = -2.0   # missing CpG / padding value used in tokenisation
MASK_VALUE    = -1.0   # mask token value used in training

METRICS       = ("mae", "pearson_r", "r2")
_HIGH_IS_GOOD = {"mae": False, "pearson_r": True, "r2": True}
_METRIC_LABEL = {"mae": "MAE (years)", "pearson_r": "Pearson r", "r2": "R²"}


# ═════════════════════════════════════════════════════════════════════════════
# 1. Paths, clocks & scalers
# ═════════════════════════════════════════════════════════════════════════════

def _ckpt_file(ckpt):
    """Accept either `best_model.pt` itself or the folder that contains it."""
    ckpt = Path(ckpt)
    return ckpt / CKPT_NAME if ckpt.is_dir() else ckpt


def find_backbone_checkpoint(model_path):
    """Return the single .pt file in the MethylGPT model folder."""
    candidates = sorted(Path(model_path).glob("*.pt"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one .pt file in {model_path}, found {len(candidates)}: "
            f"{[c.name for c in candidates]}"
        )
    return candidates[0]


def available_clocks(head_path):
    """Clock names with a trained head file (best_head_<clock>.pt) in `head_path`."""
    return sorted(p.stem[len("best_head_"):] for p in Path(head_path).glob("best_head_*.pt"))
 
 
def resolve_clocks(clocks, head_path):
    """
    Clocks to evaluate, always starting with 'age'.
    clocks=None means "'age' + every head found in head_path".
    """
    if clocks is None:
        clocks = available_clocks(head_path)
    return list(dict.fromkeys([DEFAULT_CLOCK, *clocks]))


def load_scalers(head_path, epihydra_path=None, clock=None):
    """
    Load label scalers saved by a training run (`head_path/scalers.pkl`).
 
    clock=None : return the whole {clock: scaler} dict (for multi-clock loaders)
    clock=str  : return that clock's scaler (for single-clock loaders)
 
    Returns None where nothing is saved, in which case build_dataloaders /
    build_multiclock_dataloaders fit a fresh scaler on the training split.
    """
    path = Path(head_path) / 'scalers.pkl'
    if not path.exists():
        print(f"ℹ  No scaler file at {path}; scalers will be fitted.")
        return None
 
    with open(path, "rb") as f:
        scalers = pickle.load(f)

    if epihydra_path is not None : 
        epihydra_path = Path(epihydra_path) / 'scaler.pkl'
        with open(epihydra_path, "rb") as f:
            age_scaler = pickle.load(f)
    
        scalers['age'] = age_scaler
 
    if clock is None:
        return scalers
    if clock not in scalers:
        print(f"ℹ  No saved scaler for '{clock}'; a new scaler will be fitted.")
    return scalers.get(clock)
    

# ═════════════════════════════════════════════════════════════════════════════
# 2. Checkpoint loading
# ═════════════════════════════════════════════════════════════════════════════

def _load_model_state(ckpt, device="cpu"):
    """Full AgePredictor state dict from best_model.pt (file or folder)."""
    raw = torch.load(_ckpt_file(ckpt), map_location=device)
    return raw.get("model_state", raw)


def load_head_weights(clock, ckpt, head_path, device="cpu"):
    """
    Return (head_state_dict, meta) for one clock.

    - 'age'        : the head.* weights inside best_model.pt (meta is None)
    - other clocks : head_path/best_head_<clock>.pt (meta is its training info,
                     used to check it was trained on the same LoRA backbone)
    """
    if clock == DEFAULT_CLOCK:
        state = _load_model_state(ckpt, device)
        head  = {k[len("head."):]: v for k, v in state.items() if k.startswith("head.")}
        if not head:
            raise KeyError(f"No 'head.*' keys in {_ckpt_file(ckpt)}; "
                           f"cannot load the '{clock}' head.")
        return head, None

    head_file = Path(head_path) / f"best_head_{clock}.pt"
    if not head_file.exists():
        raise FileNotFoundError(f"No head checkpoint for clock '{clock}' at {head_file}")
    meta = torch.load(head_file, map_location=device)
    return meta["head_state"], meta


def load_clock_state(ckpt, head_path, clock=DEFAULT_CLOCK, device="cpu"):
    """
    Full AgePredictor state dict for `clock`: best_model.pt with its head.*
    weights swapped for best_head_<clock>.pt (unchanged for 'age').
    """
    state = _load_model_state(ckpt, device)
    if clock != DEFAULT_CLOCK:
        head, _ = load_head_weights(clock, ckpt, head_path, device)
        state.update({f"head.{k}": v for k, v in head.items()})
    return state


# ═════════════════════════════════════════════════════════════════════════════
# 3. Model construction
# ═════════════════════════════════════════════════════════════════════════════

def default_lora_config(r, alpha, dropout=0.1):
    """LoRA config used at training time. Must match to load checkpoints."""
    return LoraConfig(r=r, lora_alpha=alpha, target_modules=LORA_TARGETS,
                      lora_dropout=dropout)

def lora_config_from_ckpt(ckpt, dropout=0.1):
    """LoRA config exactly as used in training, read from best_model.pt's run_config."""
    raw = torch.load(_ckpt_file(ckpt), map_location="cpu")
    rc  = raw.get("run_config", {}) or {}
    if "lora_r" not in rc or "lora_alpha" not in rc:
        raise KeyError(f"{_ckpt_file(ckpt)} has no lora_r / lora_alpha in run_config; "
                       f"pass lora_config explicitly.")
    print(f"LoRA from checkpoint: r={rc['lora_r']}, alpha={rc['lora_alpha']}")
    return default_lora_config(r=int(rc["lora_r"]), alpha=int(rc["lora_alpha"]), dropout=dropout)


def _build_backbone(model_path, vocab, pretrain_config, device, lora_config=None):
    """Load pretrained MethylGPT; wrap with LoRA if a config is given."""
    backbone = load_backbone(find_backbone_checkpoint(model_path), vocab, pretrain_config)
    if lora_config is not None:
        backbone = get_peft_model(backbone, lora_config)
        backbone.print_trainable_parameters()
    return backbone.to(device)


def build_age_model(model_path, vocab, pretrain_config, device, *,
                    ckpt, head_path=None, clock=DEFAULT_CLOCK,
                    num_heads=4, dropout=0.1, head_type = 'attention'):
    """
    Trained single-clock AgePredictor for inference.

    LoRA r/alpha are read from `ckpt` (best_model.pt or its folder); the head for
    `clock` is swapped in from head_path when clock != 'age'. Returns the model in
    eval mode.
    """
    lora_config = lora_config_from_ckpt(ckpt)
    backbone    = _build_backbone(model_path, vocab, pretrain_config, device, lora_config)

    model = AgePredictor(
        backbone,
        embed_dim = pretrain_config["layer_size"],
        pad_id    = vocab.vocab["<pad>"],
        num_heads = num_heads,
        dropout   = dropout,
    ).to(device)

    if head_type == 'attention' :
        pass
    elif head_type == 'probe' : 
        model.head = LinearProbeHead(pretrain_config["layer_size"]).to(device)
    else:
        raise ValueError(f"Unsupported head_type: {head_type}")

    model.load_state_dict(load_clock_state(ckpt, head_path, clock, device))
    model.eval()
    return model


def build_multiclock_model(model_path, vocab, pretrain_config, device, *,
                           ckpt, head_path, clock_names,
                           num_heads=4, dropout=0.1 , head_type = 'attention'):
    """
    Trained MultiClockPredictor for inference.

    LoRA adapters from `ckpt` (best_model.pt or its folder; r/alpha read from its
    run_config) are merged into a frozen backbone, plus one trained head per clock
    from head_path (best_head_<clock>.pt). Returns the model in eval mode.
    """
    from epihydra.run_multiclock import load_lora_adapters

    ckpt        = _ckpt_file(ckpt)
    lora_config = lora_config_from_ckpt(ckpt)

    # ── Backbone: load, merge LoRA, freeze ──────────────────────────────────
    backbone = _build_backbone(model_path, vocab, pretrain_config, device)
    backbone, _ = load_lora_adapters(backbone, ckpt, device,
                                     lora_r=lora_config.r,
                                     lora_alpha=lora_config.lora_alpha,
                                     merge=True)
    backbone.requires_grad_(False)
    backbone.eval()

    model = MultiClockPredictor(
        backbone,
        embed_dim   = pretrain_config["layer_size"],
        pad_id      = vocab.vocab["<pad>"],
        clock_names = clock_names,
        num_heads   = num_heads,
        dropout     = dropout,
    ).to(device)

    # ── Heads ────────────────────────────────────────────────────────────────
    for name in clock_names:

        if head_type == 'attention' :
            pass
        elif head_type == 'probe' : 
            model.heads[name] = LinearProbeHead(pretrain_config["layer_size"]).to(device)
        else:
            raise ValueError(f"Unsupported head_type: {head_type}")

        head_state, meta = load_head_weights(name, ckpt, head_path)
        model.heads[name].load_state_dict(head_state)

        trained_on = ((meta or {}).get("lora") or {}).get("ckpt")
        if trained_on and _ckpt_file(trained_on).resolve() != ckpt.resolve():
            print(f"  ⚠  head '{name}' was trained on backbone {trained_on}, not {ckpt}")
        src = ckpt.name if meta is None else f"best_head_{name}.pt (epoch {meta.get('epoch')})"
        print(f"  loaded head {name:<20} <- {src}")

    model.eval()
    return model

# ═════════════════════════════════════════════════════════════════════════════
# 4. Inference
# ═════════════════════════════════════════════════════════════════════════════

def ordered_loader(loader, batch_size=None):
    """Same dataset, shuffle=False, so batch order matches the split DataFrame."""
    ds = loader.dataset
    return DataLoader(ds, batch_size=batch_size or loader.batch_size,
                      shuffle=False, collate_fn=ds.collater, num_workers=0)


def _apply_masking(gene_ids, values, pad_id, frac=0.0, remove_ids=None):
    """
    Hide observed CpGs from the model by setting them to MASK_VALUE.

    remove_ids : token IDs blanked in EVERY sample (assay-level failure)
    frac       : random fraction of each sample's remaining observed CpGs

    Padding, the CLS token and already-missing CpGs are never touched.
    """
    if frac <= 0 and remove_ids is None:
        return values

    values   = values.clone()
    observed = gene_ids.ne(pad_id) & values.ne(PAD_VALUE)
    observed[:, 0] = False                                  # CLS token

    if remove_ids is not None:
        hit = observed & torch.isin(gene_ids, remove_ids)
        values[hit] = MASK_VALUE
        observed &= ~hit

    if frac > 0:
        for i in range(gene_ids.shape[0]):
            idx = observed[i].nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                continue
            n_mask = max(1, int(len(idx) * frac))
            values[i, idx[torch.randperm(len(idx), device=idx.device)[:n_mask]]] = MASK_VALUE

    return values




def _sync(device):                                                   # NEW
    if device.type == "cuda":
        torch.cuda.synchronize(device)

@torch.no_grad()
def predict_multiclock(model, loader, scalers, device, clock_names,
                        mask_frac=0.0, remove_ids=None, seed=None, impute_ref=None,
                        max_samples=None, return_time=False):
    """
    One backbone forward pass per batch, fanned out to every clock head.

    Parameters
    ----------
    loader      : unshuffled DataLoader (see ordered_loader)
    clock_names : heads to run; may contain duplicates (e.g. for timing), in which
                  case every entry is passed to the model but each clock appears
                  only once in the output
    mask_frac   : extra fraction of observed CpGs to mask (missing-feature tests)
    seed        : torch seed for the extra masking, so fractions are comparable
    impute_ref  : optional tensor from reference_by_token(). If given, every missing
                  CpG (masked -1 or originally missing -2) is replaced by its
                  reference beta before the forward pass, i.e. the same per-CpG
                  imputation the linear clocks receive. CpGs without a reference
                  value stay missing.
    max_samples : stop after this many samples (last batch is truncated)
    return_time : if True, return (df, {"forward": s, "total": s, "n": n})

    Returns
    -------
    DataFrame indexed by sample ID with '<clock>_pred' / '<clock>_true' columns,
    or (DataFrame, timing dict) if return_time=True.
    """
    model.eval()
    if seed is not None:
        torch.manual_seed(seed)
    if remove_ids is not None:
        remove_ids = torch.as_tensor(remove_ids, dtype=torch.long, device=device)

    unique_names = list(dict.fromkeys(clock_names))      # order-preserving dedupe
    preds  = {n: [] for n in unique_names}
    truths = {n: [] for n in unique_names}

    batch_ids = []
    n_seen, fwd_time = 0, 0.0
    _sync(device); t_start = time.perf_counter()

    for gene_ids, _, target_vals, ages, _, _, ids in loader:
        if max_samples is not None and n_seen + len(ids) > max_samples:
            r = max_samples - n_seen
            gene_ids, target_vals, ids = gene_ids[:r], target_vals[:r], ids[:r]
            ages = {k: v[:r] for k, v in ages.items()}
        n_seen += len(ids)

        batch_ids.extend(ids)
        gene_ids = gene_ids.to(device)
        values   = _apply_masking(gene_ids, target_vals.to(device), model.pad_id,
                                  frac=mask_frac, remove_ids=remove_ids)

        if impute_ref is not None:
            fill    = impute_ref[gene_ids]                       # reference beta per position
            missing = values.lt(0) & gene_ids.ne(model.pad_id)   # masked (-1) or missing (-2)
            missing[:, 0] = False                                # never touch <cls>
            values  = torch.where(missing & ~torch.isnan(fill), fill, values)

        _sync(device); t_fwd = time.perf_counter()
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(gene_ids, values, clock_names=clock_names)   # full list: every head runs
        _sync(device); fwd_time += time.perf_counter() - t_fwd

        for name in unique_names:
            p = out[name].float().cpu().numpy().reshape(-1, 1)
            preds[name].append(scalers[name].inverse_transform(p).ravel())
            truths[name].append(ages[name].numpy())

        if max_samples is not None and n_seen >= max_samples:
            break

    _sync(device); total_time = time.perf_counter() - t_start

    columns = {}
    for name in unique_names:
        columns[f"{name}_pred"] = np.concatenate(preds[name])
        columns[f"{name}_true"] = np.concatenate(truths[name])
    df = pd.DataFrame(columns, index=pd.Index(batch_ids, name="ID"))

    if return_time:
        return df, {"forward": fwd_time, "total": total_time, "n": n_seen}
    return df


def benchmark_multiclock(model, loader, scalers, device, clock_names,
                         n_heads=(1, 2, 3, 4),
                         n_samples=(1, 10, 50, 100, 250, 500, 1000),
                         repeats=5, warmup=2, **predict_kwargs):
    """Time predict_multiclock over head counts x sample counts.
    Returns one row per (heads, samples) with median/min times and throughput."""
    rows = []
    for k in n_heads:
        heads = clock_names[:k]
        for n in n_samples:
            for _ in range(warmup):            # CUDA init, cuDNN autotune, caches
                predict_multiclock(model, loader, scalers, device, heads,
                                   max_samples=n, **predict_kwargs)
            fwd, tot = [], []
            for _ in range(repeats):
                _, t = predict_multiclock(model, loader, scalers, device, heads,
                                          max_samples=n, return_time=True,
                                          **predict_kwargs)
                fwd.append(t["forward"]); tot.append(t["total"])
            n_actual = t["n"]                  # may be < n if the dataset is smaller
            rows.append({
                "heads": k, "samples": n_actual,
                "forward_median_s": np.median(fwd), "forward_min_s": np.min(fwd),
                "total_median_s":   np.median(tot), "total_min_s":   np.min(tot),
                "samples_per_s":    n_actual / np.median(tot),
            })
            print(f"heads={k} samples={n_actual:5d}  "
                  f"fwd={np.median(fwd)*1e3:8.2f} ms  total={np.median(tot)*1e3:8.2f} ms")
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════════
# 5. Metrics
# ═════════════════════════════════════════════════════════════════════════════

def compute_metrics(true, pred, min_samples=2):
    """
    The one place metrics are computed. NaN pairs are dropped first.

    R² is r2_score(true, pred). r and R² are NaN if either side is constant;
    everything except n is NaN if fewer than `min_samples` pairs remain.

    Returns
    -------
    dict with keys n, mae, pearson_r, r2
    """
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ok   = np.isfinite(true) & np.isfinite(pred)
    true, pred = true[ok], pred[ok]

    out = {"n": int(len(true)), "mae": np.nan, "pearson_r": np.nan, "r2": np.nan}
    if out["n"] < min_samples:
        return out

    out["mae"] = float(np.mean(np.abs(pred - true)))
    if np.std(true) > 0 and np.std(pred) > 0:
        out["pearson_r"] = float(pearsonr(true, pred)[0])
        out["r2"]        = float(r2_score(true, pred))
    return out


def print_metrics(metrics, title=None):
    """Pretty-print a compute_metrics dict."""
    print(f"\n{'─' * 40}")
    if title:
        print(f"   {title}")
    print(f"   n        : {metrics['n']}")
    print(f"   MAE      : {metrics['mae']:.2f} years")
    print(f"   R²       : {metrics['r2']:.3f}")
    print(f"   Pearson r: {metrics['pearson_r']:.3f}")
    print(f"{'─' * 40}\n")


def metrics_by_clock(predictions, clock_names, min_samples=2, **extra):
    """
    Long table, one row per clock: each clock scored against its own labels.
    `extra` key/values are added as constant columns (e.g. mask_frac=0.2).
    """
    return pd.DataFrame([
        {"clock": c, **extra,
         **compute_metrics(predictions[f"{c}_true"], predictions[f"{c}_pred"], min_samples)}
        for c in clock_names
    ])


def pairwise_metrics(predictions, clock_names, rows="pred", cols="true", min_samples=2):
    """
    n×n tables comparing every clock against every other clock.

    rows='pred', cols='true' : cross-clock performance (diagonal = own labels)
    rows='true', cols='true' : agreement between the ground-truth clocks

    Columns are treated as the reference, so R² = r2_score(col, row).

    Returns
    -------
    dict {metric: DataFrame} for metric in ('mae', 'pearson_r', 'r2', 'n')
    """
    names = list(clock_names)
    index   = pd.Index(names, name=f"{rows.capitalize()} clock")
    columns = pd.Index(names, name=f"{cols.capitalize()} clock")
    out = {m: pd.DataFrame(np.nan, index=index, columns=columns) for m in (*METRICS, "n")}

    for r in names:
        for c in names:
            m = compute_metrics(predictions[f"{c}_{cols}"], predictions[f"{r}_{rows}"],
                                min_samples)
            for key, val in m.items():
                out[key].loc[r, c] = val
    return out


def evaluate_missing_fraction(model, loader, scalers, device, clock_names,
                              mask_fractions, seed=42, min_samples=2,
                              impute_ref=None):
    """
    Per-clock performance as an increasing fraction of observed CpGs is masked.
    The same seed is reused at every fraction so results are comparable.

    impute_ref : optional tensor from reference_by_token(). If given, every
                 missing CpG (masked or originally missing) is replaced by its
                 per-CpG reference beta before prediction -- the same imputation
                 the linear clocks receive. Use the same seed with and without
                 it so both runs hide the same CpGs.

    Returns
    -------
    Long DataFrame [clock, mask_frac, imputed, n, mae, pearson_r, r2]
    """
    frames = [
        metrics_by_clock(
            predict_multiclock(model, loader, scalers, device, clock_names,
                               mask_frac=frac, seed=seed, impute_ref=impute_ref),
            clock_names, min_samples,
            mask_frac=frac, imputed=impute_ref is not None,
        )
        for frac in mask_fractions
    ]
    return pd.concat(frames, ignore_index=True)


def evaluate_systematic_removal(model, loader, scalers, device, clock_names,
                                ranked_indices, removal_fractions, min_samples=2,
                                impute_ref=None):
    """
    Remove the same CpG probes from EVERY sample, simulating an assay or
    genomic-region failure, in the order given by `ranked_indices`.

    Parameters
    ----------
    ranked_indices    : positions in the vocab-aligned CpG array (the 'data'
                        column), in removal order; index 0 is removed first.
                        From rank_cpgs().
    removal_fractions : fractions of len(ranked_indices) to remove,
                        e.g. [0.0, 0.1, ..., 0.9]
    impute_ref        : optional tensor from reference_by_token(). If given,
                        removed and originally missing CpGs are replaced by
                        their per-CpG reference beta before prediction.

    Returns
    -------
    Long DataFrame [clock, removal_frac, n_removed, total_missing, imputed,
                    n, mae, pearson_r, r2]
    total_missing is the mean fraction of vocab CpGs whose measured value the
    model did not get (real missingness + removed probes), comparable with
    evaluate_missing_fraction. With impute_ref those CpGs carry reference
    values instead, but they are still counted as missing measurements.
    """
    ranked_indices = np.asarray(ranked_indices)
    cpg_ids        = loader.dataset.vocab.CpG_ids             # array position → token ID
    missing        = np.stack([~np.isfinite(x) for x in loader.dataset.gene_datas])
    n_vocab        = missing.shape[1]
    base_missing   = missing.sum(axis=1)

    frames = []
    for frac in removal_fractions:
        n_remove = int(frac * len(ranked_indices))
        removed  = ranked_indices[:n_remove]

        # Removed probes that were already missing don't add to the total
        hidden = base_missing + n_remove - missing[:, removed].sum(axis=1)

        preds = predict_multiclock(
            model, loader, scalers, device, clock_names,
            remove_ids=cpg_ids[removed] if n_remove else None,
            impute_ref=impute_ref,
        )
        frames.append(metrics_by_clock(
            preds, clock_names, min_samples,
            removal_frac=frac, n_removed=n_remove,
            total_missing=float((hidden / n_vocab).mean()),
            imputed=impute_ref is not None,
        ))
    return pd.concat(frames, ignore_index=True)


def reference_by_token(reference, vocab, device):
    """
    Tensor indexed by token ID holding each CpG's reference beta
    (NaN where a CpG has no reference value).

    reference : pd.Series indexed by CpG name, e.g. from build_cpg_reference
    vocab     : VocabWrapper
    """
    ref    = torch.full((len(vocab.vocab),), float("nan"), dtype=torch.float32)
    known  = reference.dropna()
    names  = [c for c in known.index if c in vocab.vocab]
    if names:
        ids = torch.as_tensor(vocab.vocab.lookup_indices(names), dtype=torch.long)
        ref[ids] = torch.as_tensor(known.loc[names].to_numpy(), dtype=torch.float32)
    print(f"Reference values for {len(names):,} of {len(vocab.CpG_list):,} vocab CpGs")
    return ref.to(device)
    
    
def compute_sample_coverage(df):
    """
    Fraction of vocab CpGs actually observed for each sample.

    df : any DataFrame from build_*dataloaders with a 'data' column,
         e.g. splits['test_df'] or dataloader['df'].
    """
    coverage = [np.isfinite(row).mean() for row in df["data"]]
    return pd.Series(coverage, index=df.index, name="cpg_coverage")


def coverage_performance(predictions, coverage, clock_names, n_bins=5, min_samples=3):
    """
    Per-clock metrics within equal-width bins of real CpG coverage.

    Returns
    -------
    Long DataFrame [clock, coverage_bin, coverage_mid, n, mae, pearson_r, r2];
    bins with fewer than `min_samples` labelled samples are dropped.
    """
    merged = predictions.join(coverage.rename("cpg_coverage"), how="inner")
    edges  = np.linspace(0, 1, n_bins + 1)
    mids   = (edges[:-1] + edges[1:]) / 2
    labels = [f"{edges[i]:.0%}–{edges[i + 1]:.0%}" for i in range(n_bins)]
    codes  = pd.cut(merged["cpg_coverage"], bins=edges, labels=False, include_lowest=True)

    frames = [
        metrics_by_clock(grp, clock_names, min_samples,
                         coverage_bin=labels[int(code)], coverage_mid=mids[int(code)])
        for code, grp in merged.groupby(codes)
    ]
    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True)
    return result[result["n"] >= min_samples].reset_index(drop=True)


def rank_cpgs(df, strategy="low_variance"):
    """
    Return a vocab-ordered array of CpG token indices, ranked by a chosen
    strategy so we know which probes to remove first in systematic removal.
 
    Parameters
    ----------
    strategy : "low_variance"  — remove lowest-variance probes first
                                 (least informative across the cohort)
               "high_variance" — remove highest-variance probes first
                                 (most informative across the cohort)
               "mean"          — remove probes with highest absolute mean
                                 methylation first (most extreme first)
 
    Returns
    -------
    ranked_indices : np.ndarray of int — vocab positions, ordered so that
                     index 0 is removed first
    strategy_label : str for plot titles / legends
    """
    strategy_labels = {
        "low_variance"  : "ascending variance (least variable first)",
        "high_variance" : "descending variance (most variable first)",
        "mean"          : "descending mean absolute value (most extreme first)",
    }
    if strategy not in strategy_labels:
        raise ValueError(f"strategy must be one of {list(strategy_labels)}; got '{strategy}'")

    X  = np.stack(df["data"]) # (n_samples, n_cpgs), may contain NaN

    with np.errstate(all="ignore"):
        if strategy in ("low_variance", "high_variance"):
            stat = np.nanvar(X, axis=0)
        else:  # mean
            stat = np.nanmean(np.abs(X), axis=0)

    if strategy == "low_variance":
        # NaN probes go last — already missing so removing them has no effect
        stat  = np.where(np.isfinite(stat), stat, np.inf)
        ranked = np.argsort(stat)           # ascending: lowest variance first
    elif strategy == "high_variance":
        stat  = np.where(np.isfinite(stat), stat, -np.inf)
        ranked = np.argsort(stat)[::-1]    # descending: highest variance first
    else:  # mean
        stat  = np.where(np.isfinite(stat), stat, -np.inf)
        ranked = np.argsort(stat)[::-1]    # descending: highest mean first

    return ranked.astype(int), strategy_labels[strategy]

# ═════════════════════════════════════════════════════════════════════════════
# 6. Plotting
# ═════════════════════════════════════════════════════════════════════════════

# Typographic / style constants matching Nature Medicine figure conventions
_NM_RC = {
    "font.family"        : "sans-serif",
    "font.sans-serif"    : ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size"          : 6,
    "axes.titlesize"     : 6.5,
    "axes.titleweight"   : "bold",
    "axes.labelsize"     : 6,
    "xtick.labelsize"    : 5.5,
    "ytick.labelsize"    : 5.5,
    "legend.fontsize"    : 5.5,
    "axes.linewidth"     : 0.5,
    "xtick.major.width"  : 0.5,
    "ytick.major.width"  : 0.5,
    "xtick.major.size"   : 2,
    "ytick.major.size"   : 2,
    "lines.linewidth"    : 0.8,
    "axes.spines.top"    : False,
    "axes.spines.right"  : False,
    "svg.fonttype"       : "none",   # text stays editable in the SVG
    "pdf.fonttype"       : 42,
    "figure.dpi"         : 300,
    "savefig.dpi"        : 600,      # resolution of the rasterised dots only
    "savefig.bbox"       : "tight",
    "savefig.pad_inches" : 0.02,
}
_MM = 1 / 25.4

# Panel geometry (mm), identical to fig2.py: every scatter has 42 × 42 mm axes
_PANEL_MM  = 60      # one panel slot (180 mm page / 3)
_AX_MM     = 42
_LEFT_MM   = 14
_BOTTOM_MM = 12

# Colours: yours, unchanged
_SCATTER_FACE = "#2166AC"
_IDENTITY_COL = "#D6604D"
_REG_COL      = "#4D4D4D"

# Dot style matching fig2.py
_SCATTER_KW = dict(s=1.6, lw=0, alpha=0.35, rasterized=True)

def _clean(name):
    """Readable label from a clock column name."""
    return name.replace("_age", "").replace("_clock", "").replace("_", " ").title()


def _cmap(metric):
    """Green = good for every metric."""
    return "RdYlGn" if _HIGH_IS_GOOD[metric] else "RdYlGn_r"


def _save(fig, save_path, formats=("svg",)):
    if save_path is None:
        return
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(save_path.with_suffix(f".{fmt}"))
        print(f"Saved → {save_path.with_suffix(f'.{fmt}')}")


def _scatter_panel(ax, true, pred, xlabel, ylabel, title,
                   identity=True, regression=True, annotate=True):
    """
    One predicted-vs-reference scatter: points, y = x, regression line and
    a stats annotation. Returns the compute_metrics dict.
    """
    true, pred = np.asarray(true, dtype=float), np.asarray(pred, dtype=float)
    stats = compute_metrics(true, pred)

    ax.scatter(true, pred, s=8, facecolor=_SCATTER_FACE, edgecolor=_SCATTER_EDGE,
               linewidths=0.3, alpha=0.75, zorder=3, rasterized=True)

    lo, hi = min(true.min(), pred.min()), max(true.max(), pred.max())
    pad    = (hi - lo) * 0.04
    lims   = np.array([lo - pad, hi + pad])

    if identity:
        ax.plot(lims, lims, color=_IDENTITY_COL, lw=0.9, ls="--",
                alpha=0.8, zorder=2, label="y = x")
    if regression and stats["n"] >= 2 and np.std(true) > 0:
        m, b = np.polyfit(true, pred, 1)
        ax.plot(lims, m * lims + b, color=_REG_COL, lw=1.0,
                alpha=0.9, zorder=2, label=f"slope = {m:.2f}")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=4, fontweight="bold")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    if identity or regression:
        ax.legend(frameon=False, handlelength=1.5, handletextpad=0.4, loc="lower right")

    if annotate:
        ax.text(0.05, 0.95,
                f"r = {stats['pearson_r']:.2f}\nR² = {stats['r2']:.2f}\n"
                f"MAE = {stats['mae']:.1f}\nn = {stats['n']}",
                transform=ax.transAxes, fontsize=6, va="top",
                linespacing=1.6, color="#1a1a1a")
    return stats


# ── Scatter plots ────────────────────────────────────────────────────────────

def _panel_figure(n_panels=1):
    """Figure with n square 42 mm axes in a row, at fixed mm positions."""
    w, h = _PANEL_MM * n_panels, _PANEL_MM
    fig = plt.figure(figsize=(w * _MM, h * _MM))
    axes = [fig.add_axes([(_LEFT_MM + i * _PANEL_MM) / w, _BOTTOM_MM / h,
                          _AX_MM / w, _AX_MM / h])
            for i in range(n_panels)]
    return fig, axes


def _scatter_panel(ax, x, y, xlabel, ylabel, title=None,
                   color=_SCATTER_FACE, lims=None):
    """Square predicted-vs-target scatter. Returns a dict of stats."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if lims is None:
        lo = np.floor(min(x.min(), y.min()) / 10) * 10
        hi = np.ceil(max(x.max(), y.max()) / 10) * 10
        lims = (lo, hi)

    ax.scatter(x, y, color=color, **_SCATTER_KW)
    ax.plot(lims, lims, ls=(0, (3, 2)), lw=0.6, color=_IDENTITY_COL, zorder=1)
    slope, intercept = np.polyfit(x, y, 1)
    xx = np.asarray(lims)
    ax.plot(xx, intercept + slope * xx, lw=0.8, color=_REG_COL, zorder=3)

    r = np.corrcoef(x, y)[0, 1]
    mae = np.mean(np.abs(y - x))
    r2 = 1 - np.sum((y - x) ** 2) / np.sum((x - x.mean()) ** 2)  # vs y = x

    ax.text(0.04, 0.97, f"r = {r:.2f}\nMAE = {mae:.1f} yr\nslope = {slope:.2f}",
            transform=ax.transAxes, va="top", fontsize=5.5, linespacing=1.35)

    step = 20 if lims[1] - lims[0] > 60 else 10
    ticks = np.arange(np.ceil(lims[0] / step) * step, lims[1] + 1e-9, step)
    ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xlabel(xlabel, labelpad=2)
    ax.set_ylabel(ylabel, labelpad=2)
    if title:
        ax.set_title(title, pad=3)

    return {"n": len(x), "r": r, "r2_identity": r2, "mae": mae,
            "slope": slope, "intercept": intercept}


def plot_predictions(labels, preds, clock=DEFAULT_CLOCK, ax=None,
                     save_path=None, color=_SCATTER_FACE, lims=None):
    """Single-clock predicted vs. target scatter (notebook 01)."""
    target = "chronological age" if clock == DEFAULT_CLOCK else _clean(clock)
    with plt.rc_context(_NM_RC):
        if ax is None:
            _, (ax,) = _panel_figure(1)
        stats = _scatter_panel(ax, labels, preds,
                               xlabel=f"True {target} (years)",
                               ylabel="Predicted age (years)",
                               title=_clean(clock), color=color, lims=lims)
    _save(ax.figure, save_path)
    return ax, stats


def plot_clock_panels(predictions, clock, chron_clock=DEFAULT_CLOCK,
                      save_path=None, color=_SCATTER_FACE, lims=None):
    """
    Two-panel figure for one clock:
      left  — predicted <clock> vs. original <clock>
      right — predicted <clock> vs. chronological age

    Returns
    -------
    fig, (ax_a, ax_b), {"pred_vs_true": stats, "pred_vs_chron": stats}
    """
    cols = [f"{clock}_pred", f"{clock}_true", f"{chron_clock}_true"]
    df = predictions[cols].dropna()
    if len(df) < 2:
        raise ValueError(f"Fewer than 2 samples with all of {cols} present.")

    label = _clean(clock)
    with plt.rc_context(_NM_RC):
        fig, (ax_a, ax_b) = _panel_figure(2)
        stats_a = _scatter_panel(
            ax_a, df[f"{clock}_true"], df[f"{clock}_pred"],
            xlabel=f"Original {label} (years)",
            ylabel=f"EpiHydra {label} (years)",
            title=label, color=color, lims=lims,
        )
        stats_b = _scatter_panel(
            ax_b, df[f"{chron_clock}_true"], df[f"{clock}_pred"],
            xlabel="Chronological age (years)",
            ylabel=f"EpiHydra {label} (years)",
            color=color, lims=lims,
        )

    _save(fig, save_path)
    return fig, (ax_a, ax_b), {"pred_vs_true": stats_a, "pred_vs_chron": stats_b}


def plot_all_clock_panels(predictions, clock_names, chron_clock=DEFAULT_CLOCK,
                          save_dir=None, colors=None, lims=None):
    """plot_clock_panels for every clock except chron_clock. Returns {clock: result}.

    colors : optional {clock: hex}; falls back to _SCATTER_FACE.
    """
    from pathlib import Path
    colors = colors or {}
    results = {}
    for clock in (c for c in clock_names if c != chron_clock):
        try:
            results[clock] = plot_clock_panels(
                predictions, clock, chron_clock=chron_clock,
                save_path=Path(save_dir) / clock if save_dir else None,
                color=colors.get(clock, _SCATTER_FACE), lims=lims,
            )
            plt.show()
        except ValueError as e:
            print(f"⚠  Skipping '{clock}': {e}")
    return results


# ── Tables & heatmaps ────────────────────────────────────────────────────────

def style_metric_table(table, metric):
    """Green-to-red pandas Styler for any n×n metric table."""
    return (table.style
                 .background_gradient(cmap=_cmap(metric), axis=None)
                 .format("{:.3f}", na_rep="—")
                 .set_caption(metric))


def plot_metric_heatmap(table, metric, title=None, mask_diagonal=True, save_path=None):
    """
    Heatmap of one n×n table from pairwise_metrics. Colour limits use the
    visible (off-diagonal, non-NaN) cells only.
    """
    table = table.astype(float).copy()
    table.index   = pd.Index([_clean(n) for n in table.index],   name=table.index.name)
    table.columns = pd.Index([_clean(n) for n in table.columns], name=table.columns.name)

    k    = len(table)
    diag = np.eye(k, dtype=bool) if mask_diagonal else np.zeros((k, k), dtype=bool)
    mask = diag | table.isna().to_numpy()
    vis  = table.to_numpy()[~mask]
    vmin, vmax = (vis.min(), vis.max()) if vis.size else (None, None)

    fig, ax = plt.subplots(figsize=(k + 3, k + 3))
    sns.heatmap(table, annot=True, fmt=".2f", cmap=_cmap(metric), mask=mask,
                linewidths=0.5, vmin=vmin, vmax=vmax, ax=ax)
    ax.set_title(title or _METRIC_LABEL[metric], pad=12)
    ax.set_xlabel(table.columns.name)
    ax.set_ylabel(table.index.name)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


# ── Missing-feature plots ────────────────────────────────────────────────────

def plot_missing_fraction_curves(mask_results, metric="mae", clock_names=None,
                                 x="total_missing", ax=None, save_path=None):
    """
    Line per clock: performance vs. missing CpGs (evaluate_missing_fraction).

    x : "total_missing" — real + injected missingness (% of all vocab CpGs)
        "mask_frac"     — injected masking only (% of observed CpGs)
    """
    clock_names = clock_names or mask_results["clock"].unique().tolist()
    xlabel = {"total_missing": "Total CpGs missing (%)",
              "mask_frac":     "Additional CpGs masked (%)"}[x]

    with plt.rc_context(_NM_RC):
        if ax is None:
            fig, ax = plt.subplots(figsize=(89 * _MM, 70 * _MM), constrained_layout=True)
        else:
            fig = ax.figure

        cmap = plt.get_cmap("tab10")
        for i, name in enumerate(clock_names):
            sub = mask_results[mask_results["clock"] == name].sort_values(x)
            ax.plot(sub[x] * 100, sub[metric], marker="o", markersize=3,
                    lw=1.0, color=cmap(i), label=_clean(name))

        if x == "total_missing":
            base = mask_results["total_missing"].min()
            ax.axvline(base * 100, color="grey", lw=0.6, ls=":", zorder=0)
            ax.set_xlim(right=100)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(_METRIC_LABEL[metric])
        ax.set_title("Clock performance vs. missing CpGs", pad=4, fontweight="bold")
        ax.legend(frameon=False, loc="best")
        if not _HIGH_IS_GOOD[metric]:
            ax.set_ylim(bottom=0)

    _save(fig, save_path)
    return fig, ax


def plot_systematic_removal_curves(systematic_results, random_results=None,
                                   metric="mae", clock_names=None,
                                   strategy_label="systematic",
                                   x="total_missing", save_path=None):
    """
    One subplot per clock: performance vs. fraction of probes systematically
    removed. If `random_results` (evaluate_missing_fraction) is given, the random
    masking curve is overlaid dashed, so the gap shows whether probe identity
    matters or any missing data hurts equally.
    """
    clock_names = clock_names or systematic_results["clock"].unique().tolist()
    n_clocks    = len(clock_names)

    with plt.rc_context(_NM_RC):
        fig, axes = plt.subplots(1, n_clocks, figsize=(min(183, 55 * n_clocks) * _MM, 65 * _MM),
                                 sharey=True, constrained_layout=True, squeeze=False)
        axes = axes[0]
        cmap = plt.get_cmap("tab10")

        for i, (ax, name) in enumerate(zip(axes, clock_names)):
            sub = systematic_results[systematic_results["clock"] == name].sort_values(x)
            ax.plot(sub[x] * 100, sub[metric], marker="o", markersize=3,
                    lw=1.0, color=cmap(i), label=strategy_label)

            if random_results is not None:
                rsub = random_results[random_results["clock"] == name].sort_values(x)
                ax.plot(rsub[x] * 100, rsub[metric], marker="s", markersize=3,
                        lw=1.0, color=cmap(i), ls="--", alpha=0.6, label="random")

            ax.set_title(_clean(name), pad=4, fontweight="bold")
            ax.set_xlabel("Total CpGs missing (%)" if x == "total_missing" else "CpGs removed (%)")
            if not _HIGH_IS_GOOD[metric]:
                ax.set_ylim(bottom=0)
            ax.legend(frameon=False, fontsize=5)

        axes[0].set_ylabel(_METRIC_LABEL[metric])
        fig.suptitle(f"Systematic probe removal — {_METRIC_LABEL[metric]}",
                     fontsize=8, fontweight="bold")

    _save(fig, save_path)
    return fig, axes


def plot_coverage_performance(coverage_results, metric="mae", clock_names=None,
                              save_path=None):
    """One subplot per clock, one bar per real-coverage bin (coverage_performance)."""
    clock_names = clock_names or coverage_results["clock"].unique().tolist()
    n_clocks    = len(clock_names)

    with plt.rc_context(_NM_RC):
        fig, axes = plt.subplots(1, n_clocks, figsize=(min(183, 50 * n_clocks) * _MM, 60 * _MM),
                                 sharey=True, constrained_layout=True, squeeze=False)
        axes = axes[0]
        cmap = plt.get_cmap("Blues")

        for ax, name in zip(axes, clock_names):
            ax.set_title(_clean(name), pad=4, fontweight="bold")
            sub = coverage_results[coverage_results["clock"] == name].sort_values("coverage_mid")
            if sub.empty:
                continue

            colours = [cmap(0.35 + 0.6 * i / max(len(sub) - 1, 1)) for i in range(len(sub))]
            bars = ax.bar(sub["coverage_bin"], sub[metric], color=colours,
                          edgecolor="white", linewidth=0.4, width=0.6)
            offset = np.nanmax(np.abs(sub[metric])) * 0.02
            for bar, n in zip(bars, sub["n"]):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + offset,
                        f"n={n}", ha="center", va="bottom", fontsize=5)

            ax.set_xlabel("CpG coverage")
            ax.tick_params(axis="x", rotation=30)
            if not _HIGH_IS_GOOD[metric]:
                ax.set_ylim(bottom=0)

        axes[0].set_ylabel(_METRIC_LABEL[metric])
        fig.suptitle(f"{_METRIC_LABEL[metric]} by real CpG coverage",
                     fontsize=8, fontweight="bold")

    _save(fig, save_path)
    return fig, axes


import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path
from scipy import stats

# Uses _NM_RC and _MM from plot_style.py
CLOCK_COLOR = {"Horvath": "#0072B2", "Hannum": "#009E73", "PhenoAge": "#CC79A7"}
_EDGE, _REF = "#1A1A1A", "#4D4D4D"
_GROUP_COLORS = ("#DDDDDD", "#F0B27A")       # negative group, positive group

_CLOCK_DISPLAY = {
    "horvath": "Horvath", "hannum": "Hannum", "phenoage": "PhenoAge",
    "grimage": "GrimAge", "dunedinpace": "DunedinPACE",
    "pcphenoage": "PC-PhenoAge", "pcgrimage": "PC-GrimAge",
    "skinblood": "Skin & blood",
}

# Geometry (mm): same column grid as the trajectory row (58 mm slots,
# 44 × 34 mm axes), so the two panels sit under the first two trajectory
# panels and leave the third slot free for another panel.
_LEFT, _COL, _AX_W, _AX_H = 14, 58, 44, 34
_TOP, _BOTTOM = 7, 11


def _p_text(p):
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "P < 0.001"
    return f"P = {p:.3f}" if p < 0.01 else f"P = {p:.2f}"


def plot_clock_application_discrimination(
    df,
    group_col="hivstatus",
    positive_label="Positive",
    subject_col="ID_raw",
    chronological_col="age_true",
    clocks=None,
    acceleration="residual",
    pair_agg="mean",
    n_boot=2000,
    random_state=0,
    group_colors=_GROUP_COLORS,
    output_path=None,
):
    """
    Paired comparison of age acceleration between two conditions measured in
    the same participants (e.g. before vs after ART), for measured clocks
    (left) and EpiHydra (right).

    Test: Wilcoxon signed-rank on within-participant differences
    (positive − negative group), two-sided, no multiple-testing correction.
    Participants without a sample in both groups are excluded. If a participant
    has several samples in one group they are combined with `pair_agg`.

    Returns
    -------
    fig
    stats_table      : per clock × source – n pairs, medians, mean difference
                       and Cohen's dz with 95% participant-bootstrap CIs, P
    comparison_table : per clock – |dz| EpiHydra minus |dz| measured, with a
                       paired bootstrap CI (same participants resampled), i.e. a
                       direct test of whether EpiHydra detects a larger effect
    """
    if acceleration not in {"residual", "difference"}:
        raise ValueError("acceleration must be 'residual' or 'difference'")

    data = df.copy()
    if data.index.name is not None and group_col not in data.columns:
        data = data.reset_index()
    for col in (group_col, chronological_col, subject_col):
        if col not in data.columns:
            raise KeyError(f"Column '{col}' not found in the table.")

    data = data[data[group_col].notna()].copy()
    data[group_col] = data[group_col].astype(str).str.strip()
    levels = sorted(data[group_col].unique())
    if len(levels) != 2:
        raise ValueError(f"'{group_col}' must have exactly two levels, found: {levels}")
    if positive_label not in levels:
        raise ValueError(f"positive_label '{positive_label}' not in {levels}")
    negative_label = next(l for l in levels if l != positive_label)
    ordered = [negative_label, positive_label]

    # ---- clocks ----------------------------------------------------------
    if clocks is None:
        clocks = {}
        for column in data.columns:
            if column.endswith("_age_pred"):
                prefix = column[: -len("_age_pred")]
                if prefix and f"{prefix}_age_true" in data.columns:
                    key = prefix.lower().replace("_", "")
                    clocks[_CLOCK_DISPLAY.get(key, prefix.replace("_", " ").title())] = prefix
    if not clocks:
        raise ValueError("No <clock>_age_pred / <clock>_age_true column pairs found.")
    clock_names = list(clocks)

    # ---- age acceleration (fitted on the whole cohort, all samples) ------
    chron = pd.to_numeric(data[chronological_col], errors="coerce").to_numpy(float)

    def accelerate(values):
        if acceleration == "difference":
            return values - chron
        ok = np.isfinite(values) & np.isfinite(chron)
        out = np.full(len(values), np.nan)
        if ok.sum() >= 3:
            slope, icpt = np.polyfit(chron[ok], values[ok], 1)
            out[ok] = values[ok] - (slope * chron[ok] + icpt)
        return out

    sources = (("measured", "_age_true"), ("predicted", "_age_pred"))
    for clock, prefix in clocks.items():
        for source, suffix in sources:
            vals = pd.to_numeric(data[f"{prefix}{suffix}"], errors="coerce").to_numpy(float)
            data[f"_eaa_{clock}_{source}"] = accelerate(vals)

    # ---- paired statistics -------------------------------------------------
    rng = np.random.default_rng(random_state)
    pairs, rows, comp_rows = {}, [], []

    for clock in clock_names:
        wide = {}
        for source, _ in sources:
            w = (data.groupby([subject_col, group_col])[f"_eaa_{clock}_{source}"]
                     .agg(pair_agg).unstack(group_col))
            wide[source] = w.reindex(columns=ordered).dropna()
        # same participants in both panels, so the comparison is paired
        common = wide["measured"].index.intersection(wide["predicted"].index)
        n = len(common)
        boot_idx = rng.integers(0, n, (n_boot, n)) if n_boot and n > 1 else None
        dz_boot = {}

        for source, _ in sources:
            w = wide[source].loc[common]
            pairs[(clock, source)] = w
            d = (w[positive_label] - w[negative_label]).to_numpy()
            row = {"clock": clock, "source": source, "n_pairs": n,
                   f"median_{negative_label}": w[negative_label].median(),
                   f"median_{positive_label}": w[positive_label].median()}
            if n < 2:
                rows.append(row)
                continue
            sd = d.std(ddof=1)
            row.update(mean_diff=d.mean(), median_diff=np.median(d),
                       dz=d.mean() / sd if sd else np.nan,
                       p_value=stats.wilcoxon(d, alternative="two-sided").pvalue)
            if boot_idx is not None:
                bd = d[boot_idx]
                means = bd.mean(1)
                dzs = means / bd.std(1, ddof=1)
                dz_boot[source] = dzs
                row["mean_diff_lo"], row["mean_diff_hi"] = np.percentile(means, [2.5, 97.5])
                row["dz_lo"], row["dz_hi"] = np.nanpercentile(dzs, [2.5, 97.5])
            rows.append(row)

        if len(dz_boot) == 2:
            delta = np.abs(dz_boot["predicted"]) - np.abs(dz_boot["measured"])
            m = next(r for r in rows if r["clock"] == clock and r["source"] == "measured")
            p = next(r for r in rows if r["clock"] == clock and r["source"] == "predicted")
            lo, hi = np.nanpercentile(delta, [2.5, 97.5])
            comp_rows.append({"clock": clock, "n_pairs": n,
                              "abs_dz_measured": abs(m["dz"]),
                              "abs_dz_epihydra": abs(p["dz"]),
                              "delta_abs_dz": abs(p["dz"]) - abs(m["dz"]),
                              "delta_lo": lo, "delta_hi": hi})

    from statsmodels.stats.multitest import multipletests
    
    stats_table = pd.DataFrame(rows)
    stats_table["p_adj"] = np.nan
    for source, idx in stats_table.groupby("source").groups.items():
        p = stats_table.loc[idx, "p_value"]
        ok = p.notna()
        if ok.any():
            stats_table.loc[p[ok].index, "p_adj"] = multipletests(
                p[ok], method="fdr_bh")[1]
    comparison_table = pd.DataFrame(comp_rows)

    # ---- figure ----------------------------------------------------------
    W = _LEFT + _COL + _AX_W + 4
    H = _TOP + _AX_H + _BOTTOM
    all_vals = np.concatenate([w.to_numpy().ravel() for w in pairs.values()])
    all_vals = all_vals[np.isfinite(all_vals)]
    lo, hi = (all_vals.min(), all_vals.max()) if all_vals.size else (-1, 1)
    span = (hi - lo) or 1.0
    ylim = (lo - 0.05 * span, hi + 0.20 * span)
    jitter_rng = np.random.default_rng(random_state + 1)
    width = 0.32

    with mpl.rc_context(_NM_RC):
        fig = plt.figure(figsize=(W * _MM, H * _MM))
        axes = [fig.add_axes([(_LEFT + i * _COL) / W, _BOTTOM / H, _AX_W / W, _AX_H / H])
                for i in range(2)]

        for ax, (source, _), title in zip(axes, sources, ("Measured clock", "EpiHydra")):
            for i, clock in enumerate(clock_names):
                w = pairs[(clock, source)]
                for j, level in enumerate(ordered):
                    v = w[level].to_numpy()
                    if v.size == 0:
                        continue
                    pos = i + (j - 0.5) * width * 1.15
                    bp = ax.boxplot(
                        v, positions=[pos], widths=width, showfliers=False,
                        patch_artist=True,
                        medianprops=dict(color=_EDGE, lw=0.8),
                        boxprops=dict(lw=0.5, edgecolor=_EDGE),
                        whiskerprops=dict(lw=0.5, color=_EDGE),
                        capprops=dict(lw=0.5, color=_EDGE),
                    )
                    bp["boxes"][0].set_facecolor(group_colors[j])
                    ax.scatter(pos + jitter_rng.uniform(-width * 0.28, width * 0.28, v.size),
                               v, s=1.0, lw=0.2, facecolor="white", edgecolor=_EDGE,
                               alpha=0.5, zorder=3, rasterized=True)

                r = stats_table[(stats_table.clock == clock) &
                                (stats_table.source == source)].iloc[0]
                ax.text(i, hi + 0.06 * span, _p_text(r.get("p_adj", np.nan)),
                        ha="center", va="bottom", fontsize=5.5, color=_REF)

            ax.axhline(0, color=_REF, lw=0.5, ls=(0, (3, 2)), zorder=0)
            ax.set_xticks(range(len(clock_names)), clock_names)
            for lab, clock in zip(ax.get_xticklabels(), clock_names):
                lab.set_color(CLOCK_COLOR.get(clock, _EDGE))
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.6, len(clock_names) - 0.4)
            ax.set_ylim(ylim)
            ax.set_title(title, loc="left", fontweight="bold", pad=3)

        axes[0].set_ylabel("Age acceleration (years)")
        axes[1].set_yticklabels([])

        n_pairs = int(stats_table["n_pairs"].max())
        fig.legend(
            handles=[Patch(facecolor=group_colors[j], edgecolor=_EDGE, lw=0.5,
                           label=level) for j, level in enumerate(ordered)],
            title=f"n = {n_pairs} participants", title_fontsize=5.5,
            frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.0),
            ncol=2, fontsize=5.5, handlelength=1.0, columnspacing=1.0,
            handletextpad=0.4,
        )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)
        print(f"saved {output_path}")

    return fig, stats_table, comparison_table

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from statsmodels.nonparametric.smoothers_lowess import lowess

# Uses _NM_RC and _MM from plot_style.py
CLOCK_COLOR = {"Horvath": "#0072B2", "Hannum": "#009E73", "PhenoAge": "#CC79A7"}
MEASURED_COLOR = "#7A7A7A"


def _lowess_on_grid(x, y, grid, frac):
    """LOWESS fit evaluated on `grid`; NaN outside the range of x."""
    fit = lowess(y, x, frac=frac, return_sorted=True)
    xs, idx = np.unique(fit[:, 0], return_index=True)
    out = np.interp(grid, xs, fit[idx, 1])
    out[(grid < xs[0]) | (grid > xs[-1])] = np.nan
    return out


def _cluster_bootstrap_lowess(x, y, subjects, grid, frac, n_boot, rng):
    """LOWESS trend with a 95% CI from resampling participants, not samples,
    so repeated measures from one person stay together."""
    groups = pd.Series(np.arange(len(x))).groupby(subjects).apply(np.array)
    group_idx = list(groups.values)
    fit = _lowess_on_grid(x, y, grid, frac)
    boots = np.full((n_boot, len(grid)), np.nan)
    for b in range(n_boot):
        pick = rng.integers(0, len(group_idx), len(group_idx))
        idx = np.concatenate([group_idx[i] for i in pick])
        boots[b] = _lowess_on_grid(x[idx], y[idx], grid, frac)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return fit, lo, hi


def plot_clock_art_trajectories(
    df,
    x_col="time_since_ART",
    subject_col="ID_raw",
    age_col="chron_age",
    clocks=("Horvath", "Hannum", "PhenoAge"),
    acceleration="residual",
    frac=2 / 3,
    n_boot=500,
    xlim=(-20, 20),
    sharey=True,
    show_individuals=False,
    output_path=None,
    random_state=42,
):
    """
    Epigenetic age acceleration around ART initiation, one panel per clock.
    Measured clock (grey) and EpiHydra prediction (clock colour) are overlaid,
    each as a LOWESS trend with a 95% participant-level bootstrap CI.

    acceleration : "residual" (default) – residual from regressing clock age
                   on chronological age, so both curves are centred on 0;
                   "difference" – clock age minus chronological age.
    frac         : LOWESS span (seaborn's default was 2/3).
    show_individuals : draw faint per-participant EpiHydra trajectories.

    Returns fig, axes, data (with EAA columns), trends
    (trends[(clock, source)] = DataFrame of grid, fit, lo, hi).
    """
    prefixes = {"Horvath": "horvath", "Hannum": "hannum", "PhenoAge": "phenoage"}
    if acceleration not in {"difference", "residual"}:
        raise ValueError("acceleration must be 'difference' or 'residual'")

    data = df.copy()
    required = [x_col, subject_col, age_col]
    for clock in clocks:
        if clock not in prefixes:
            raise ValueError(f"Unknown clock: {clock}")
        required += [f"{prefixes[clock]}_age_true", f"{prefixes[clock]}_age_pred"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")

    for col in [x_col, age_col]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=[x_col, subject_col, age_col]).copy()

    # ------------------------------------------------------------- EAA ----
    eaa_cols = {}
    for clock in clocks:
        p = prefixes[clock]
        for source, suffix in [("measured", "_age_true"), ("predicted", "_age_pred")]:
            vals = pd.to_numeric(data[f"{p}{suffix}"], errors="coerce")
            col = f"{p}_{source}_EAA"
            if acceleration == "difference":
                data[col] = vals - data[age_col]
            else:
                ok = vals.notna()
                res = np.full(len(data), np.nan)
                if ok.sum() >= 3:
                    a = data.loc[ok, age_col].to_numpy()
                    slope, icpt = np.polyfit(a, vals[ok], 1)
                    res[ok.to_numpy()] = vals[ok].to_numpy() - (slope * a + icpt)
                data[col] = res
            eaa_cols[(clock, source)] = col

    # ---------------------------------------------------------- layout ----
    n = len(clocks)
    COL, AX_W, AX_H = 58, 44, 34          # mm
    LEFT, TOP, BOTTOM = 14, 7, 11
    W = LEFT + COL * (n - 1) + AX_W + 4
    H = TOP + AX_H + BOTTOM
    rng = np.random.default_rng(random_state)
    trends = {}

    with plt.rc_context(_NM_RC):
        fig = plt.figure(figsize=(W * _MM, H * _MM))
        axes = [fig.add_axes([(LEFT + i * COL) / W, BOTTOM / H, AX_W / W, AX_H / H])
                for i in range(n)]

        for ax, clock in zip(axes, clocks):
            colors = {"measured": MEASURED_COLOR, "predicted": CLOCK_COLOR[clock]}

            if show_individuals:
                col = eaa_cols[(clock, "predicted")]
                for _, g in data[[subject_col, x_col, col]].dropna().groupby(subject_col):
                    if len(g) > 1:
                        g = g.sort_values(x_col)
                        ax.plot(g[x_col], g[col], color=colors["predicted"],
                                lw=0.3, alpha=0.12, zorder=1)

            for source, z in [("measured", 2), ("predicted", 3)]:
                col = eaa_cols[(clock, source)]
                d = data[[subject_col, x_col, col]].dropna()
                if len(d) < 5:
                    continue
                x, y = d[x_col].to_numpy(float), d[col].to_numpy(float)
                lo_x = max(x.min(), xlim[0]) if xlim else x.min()
                hi_x = min(x.max(), xlim[1]) if xlim else x.max()
                grid = np.linspace(lo_x, hi_x, 200)
                fit, lo, hi = _cluster_bootstrap_lowess(
                    x, y, d[subject_col].to_numpy(), grid, frac, n_boot, rng)
                trends[(clock, source)] = pd.DataFrame(
                    {"grid": grid, "fit": fit, "lo": lo, "hi": hi})
                ax.fill_between(grid, lo, hi, color=colors[source], alpha=0.18,
                                lw=0, zorder=z)
                ax.plot(grid, fit, color=colors[source], lw=1.2, zorder=z + 0.5,
                        ls="-" if source == "predicted" else (0, (3, 1.5)))

            ax.axvline(0, color="#555555", ls="--", lw=0.5, zorder=0)
            ax.axhline(0, color="#555555", ls=":", lw=0.4, zorder=0)
            if xlim:
                ax.set_xlim(xlim)
            ax.set_title(clock, color=CLOCK_COLOR[clock], fontweight="bold", pad=3)
            ax.set_xlabel("Time since ART start (years)")

        axes[0].set_ylabel("Age acceleration (years)")
        if sharey:
            lims = [a.get_ylim() for a in axes]
            yl = (min(l[0] for l in lims), max(l[1] for l in lims))
            for a in axes:
                a.set_ylim(yl)
            for a in axes[1:]:
                a.set_yticklabels([])

        axes[0].legend(handles=[
            Line2D([0], [0], color=MEASURED_COLOR, lw=1.2, ls=(0, (3, 1.5)),
                   label="Measured clock"),
            Line2D([0], [0], color=CLOCK_COLOR[clocks[0]], lw=1.2,
                   label="EpiHydra"),
        ], frameon=False, loc="lower left", fontsize=5.5, handlelength=2)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)
        print(f"Saved: {output_path}")

    return fig, axes, data, trends

# ═════════════════════════════════════════════════════════════════════════════
# 7. Feature importance (integrated gradients)
# ═════════════════════════════════════════════════════════════════════════════
#
# Paste this section at the end of eval_utils.py. It only uses imports that
# eval_utils already has (numpy as np, pandas as pd, torch, scipy.stats as
# stats); tqdm and warnings are imported inside the functions.
#
# Integrated gradients (IG) for one sample x, baseline x', and one clock head f:
#
#     IG_i = (x_i - x'_i) * ∫₀¹ ∂f(x' + α(x - x')) / ∂x_i  dα
#
# The integral is approximated with Gauss–Legendre quadrature over α. IG is
# "complete": Σ_i IG_i = f(x) - f(x'), which every run checks per sample.
#
# Attributions are taken with respect to the methylation VALUE tensor that the
# backbone's continuous value encoder receives. Only observed CpGs are
# attributed: CLS, padding and missing CpGs (value -2) keep their input value
# in the baseline, so their attribution is exactly zero.


def cpg_names(vocab):
    """Probe names in the order of the 'data' arrays (vocab.CpG_ids order)."""
    return [vocab.vocab.lookup_token(int(t)) for t in vocab.CpG_ids]


def mean_reference_by_token(df, vocab, device):
    """
    Per-CpG mean beta of df['data'] as a token-indexed tensor, for use as the
    IG baseline (NaN where a CpG is never observed). Same layout as
    reference_by_token().

    df : DataFrame from build_*dataloaders with a 'data' column, ideally the
         TRAINING split (dataloader['train_df']); the evaluation cohort works
         if the training data are not loaded.
    """
    import warnings

    X = np.stack(df["data"].to_list()).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)   # all-NaN probes
        mean = np.nanmean(X, axis=0)

    ref = torch.full((len(vocab.vocab),), float("nan"), dtype=torch.float32)
    ref[torch.as_tensor(vocab.CpG_ids, dtype=torch.long)] = torch.as_tensor(mean)
    print(f"Baseline: mean beta of {len(df):,} samples for "
          f"{int(np.isfinite(mean).sum()):,} of {len(mean):,} vocab CpGs")
    return ref.to(device)


def _encode_with_grad(model, gene_ids, values):
    """
    MultiClockPredictor.encode() without its torch.no_grad(), so gradients can
    flow from the clock heads back to the input values. The backbone weights
    stay frozen (requires_grad=False); only the input carries gradients.
    """
    mask, captured = gene_ids.eq(model.pad_id), {}
    hook = model.backbone.transformer_encoder.register_forward_hook(
        lambda module, inp, out: captured.update(hidden=out)
    )
    try:
        model.backbone(gene_ids, values, src_key_padding_mask=mask, batch_labels=None)
    finally:
        hook.remove()
    return captured["hidden"], mask


def integrated_gradients_multiclock(
    model,
    dataset,
    scalers,
    device,
    baseline_ref,
    clock_names=None,
    n_samples=200,
    sample_ids=None,
    n_steps=32,
    ig_batch_size=16,
    seed=42,
    amp=True,
    grad_scale=1024.0,
    return_per_sample=False,
    verbose=True,
):
    """
    CpG importance for every clock head of a MultiClockPredictor via
    integrated gradients, in years of predicted age.

    For each sample, the backbone runs once per chunk of interpolation steps
    and the gradient of every head is taken from that shared forward pass.

    Parameters
    ----------
    model         : MultiClockPredictor from build_multiclock_model (eval mode)
    dataset       : the MultiClockDataset, e.g. dataloader['loader'].dataset
                    (build it with mask_ratio=0 so inputs are unmasked)
    scalers       : {clock: MinMaxScaler}; used to express attributions in years
    baseline_ref  : token-indexed tensor of baseline betas, from
                    mean_reference_by_token() or reference_by_token()
    clock_names   : heads to explain; None = all heads of the model
    n_samples     : random subset size (None = every sample in the dataset)
    sample_ids    : explicit list of sample IDs (overrides n_samples)
    n_steps       : Gauss–Legendre nodes for the α integral (16–64)
    ig_batch_size : interpolated inputs per forward pass; lower it if you run
                    out of GPU memory, raise it if memory allows
    amp           : fp16 autocast as in training/inference. Set False only if
                    the backbone runs in fp32 (flash attention needs fp16)
    grad_scale    : the head output is multiplied by this before backward and
                    the gradient divided by it afterwards, so small gradients
                    do not underflow in fp16. Has no effect on the result.
    return_per_sample : also return per-sample attribution matrices
                    (n_samples × n_CpGs per clock; ~40 MB per clock for 200)

    Returns
    -------
    dict with
      'importance' : {clock: DataFrame indexed by CpG probe, sorted by
                     importance} with columns
                       mean_abs_attr  mean |attribution| in years over the
                                      samples where the CpG was observed
                       mean_attr      mean signed attribution (direction)
                       n_observed     samples in which the CpG was observed
                       frac_observed  n_observed / number of samples
                       rank           1 = most important
      'checks'     : DataFrame, one row per sample × clock: prediction at the
                     input and at the baseline (years), their difference
                     ('delta'), the summed attributions ('sum_attr') and the
                     completeness error. sum_attr should ≈ delta.
      'sample_ids' : the samples explained
      'per_sample' : {clock: DataFrame samples × CpGs}, if return_per_sample
    """
    try:
        from tqdm.auto import tqdm
    except ImportError:                                   # plain loop if no tqdm
        def tqdm(x, **_):
            return x

    clock_names = list(clock_names or model.clock_names)
    model.eval()                     # BatchNorm uses running stats → samples independent
    use_amp = amp and device.type == "cuda"

    # ── Samples ──────────────────────────────────────────────────────────────
    all_ids = [str(s) for s in dataset.sample_ids]
    if sample_ids is not None:
        pos = {s: i for i, s in enumerate(all_ids)}
        idx = [pos[str(s)] for s in sample_ids]
    elif n_samples is None or n_samples >= len(all_ids):
        idx = list(range(len(all_ids)))
    else:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(all_ids), n_samples, replace=False).tolist())

    # ── Quadrature over α ∈ [0, 1] ──────────────────────────────────────────
    nodes, weights = np.polynomial.legendre.leggauss(n_steps)
    alphas = torch.tensor((nodes + 1) / 2, dtype=torch.float32, device=device)
    alpha_w = torch.tensor(weights / 2, dtype=torch.float32, device=device)

    # ── Accumulators, indexed by token ID ───────────────────────────────────
    vocab   = dataset.vocab
    n_tok   = len(vocab.vocab)
    cpg_ids = torch.as_tensor(vocab.CpG_ids, dtype=torch.long, device=device)
    years   = {c: float(scalers[c].data_range_[0]) for c in clock_names}
    sum_abs = {c: torch.zeros(n_tok, dtype=torch.float64, device=device) for c in clock_names}
    sum_sgn = {c: torch.zeros(n_tok, dtype=torch.float64, device=device) for c in clock_names}
    n_obs   = torch.zeros(n_tok, dtype=torch.float64, device=device)
    per_sample = {c: [] for c in clock_names} if return_per_sample else None
    checks = []

    def to_years(c, v):
        return float(scalers[c].inverse_transform(np.array([[v]], dtype=float))[0, 0])

    for i in tqdm(idx, desc="Integrated gradients", disable=not verbose):
        gene_ids, _, values, _, _, _, ids = dataset.collater([dataset[i]])
        g = gene_ids.to(device)                          # (1, L)
        x = values.to(device).float()                    # (1, L), unmasked betas

        # Attribute only observed CpGs that have a baseline value
        ref = baseline_ref[g]
        attributable = g.ne(model.pad_id) & x.ge(0) & ~torch.isnan(ref)
        attributable[:, 0] = False                       # CLS token
        base = torch.where(attributable, ref, x)         # = x where not attributable
        diff = (x - base)[0]                             # (L,), 0 where not attributable

        # ── Path integral of the gradients ──────────────────────────────────
        grads = {c: torch.zeros_like(diff) for c in clock_names}
        for start in range(0, n_steps, ig_batch_size):
            a  = alphas[start:start + ig_batch_size]
            wa = alpha_w[start:start + ig_batch_size].view(-1, 1)
            k  = len(a)
            xi = (base + a.view(-1, 1) * diff.view(1, -1)).detach().requires_grad_(True)

            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=use_amp):
                hidden, mask = _encode_with_grad(model, g.repeat(k, 1), xi)
                outs = [model.heads[c](hidden, key_padding_mask=mask)[0]
                        for c in clock_names]

            for j, (c, out) in enumerate(zip(clock_names, outs)):
                (gr,) = torch.autograd.grad(
                    out.float().sum() * grad_scale, xi,
                    retain_graph=j < len(clock_names) - 1,
                )
                grads[c] += (gr.float() / grad_scale * wa).sum(0)
            del hidden, outs, xi, mask

        # ── Predictions at input and baseline (completeness check) ──────────
        with torch.no_grad(), torch.autocast(device_type=device.type,
                                             dtype=torch.float16, enabled=use_amp):
            hidden, mask = _encode_with_grad(model, g.repeat(2, 1), torch.cat([x, base]))
            ends = {c: model.heads[c](hidden, key_padding_mask=mask)[0].float()
                    for c in clock_names}

        # ── Accumulate ──────────────────────────────────────────────────────
        tok = g[0]
        n_obs.index_add_(0, tok, attributable[0].double())
        sid = str(ids[0])
        for c in clock_names:
            attr = grads[c] * diff * years[c]            # (L,), years
            sum_abs[c].index_add_(0, tok, attr.abs().double())
            sum_sgn[c].index_add_(0, tok, attr.double())

            pred_x, pred_b = ends[c][0].item(), ends[c][1].item()
            delta = (pred_x - pred_b) * years[c]
            total = float(attr.sum())
            checks.append({
                "ID": sid, "clock": c,
                "pred": to_years(c, pred_x), "pred_baseline": to_years(c, pred_b),
                "delta": delta, "sum_attr": total,
                "abs_error": abs(total - delta),
                "rel_error": abs(total - delta) / max(abs(delta), 1e-6),
            })

            if per_sample is not None:
                v = torch.zeros(n_tok, dtype=torch.float32, device=device)
                v.index_add_(0, tok, attr)
                per_sample[c].append(v[cpg_ids].cpu().numpy())

    # ── Summaries per clock ─────────────────────────────────────────────────
    names     = cpg_names(vocab)
    n_o       = n_obs[cpg_ids].cpu().numpy()
    explained = [all_ids[i] for i in idx]
    importance = {}
    for c in clock_names:
        sa = sum_abs[c][cpg_ids].cpu().numpy()
        ss = sum_sgn[c][cpg_ids].cpu().numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            df = pd.DataFrame({
                "mean_abs_attr": np.where(n_o > 0, sa / n_o, np.nan),
                "mean_attr"    : np.where(n_o > 0, ss / n_o, np.nan),
                "n_observed"   : n_o.astype(int),
                "frac_observed": n_o / len(idx),
            }, index=pd.Index(names, name="CpG"))
        df["rank"] = df["mean_abs_attr"].rank(ascending=False, method="first")
        importance[c] = df.sort_values("rank", na_position="last")

    out = {"importance": importance, "checks": pd.DataFrame(checks), "sample_ids": explained}
    if per_sample is not None:
        out["per_sample"] = {
            c: pd.DataFrame(np.stack(v), index=pd.Index(explained, name="ID"), columns=names)
            for c, v in per_sample.items()
        }

    if verbose:
        ck = out["checks"]
        print("\nCompleteness check (sum of attributions vs prediction difference):")
        for c in clock_names:
            sub = ck[ck["clock"] == c]
            print(f"  {c:<16} median abs error {sub['abs_error'].median():.3f} y  |  "
                  f"median rel error {sub['rel_error'].median():.1%}")
    return out


def top_cpgs_table(importance, top_k=20, min_frac_observed=0.5):
    """
    Side-by-side table of the top_k CpGs per clock (probe name and mean |IG|),
    ignoring CpGs observed in fewer than min_frac_observed of the samples.
    """
    cols = {}
    for c, df in importance.items():
        top = df[df["frac_observed"] >= min_frac_observed].nsmallest(top_k, "rank")
        cols[(c, "CpG")]           = top.index.to_list()
        cols[(c, "mean_abs_attr")] = top["mean_abs_attr"].round(4).to_list()
        cols[(c, "mean_attr")]     = top["mean_attr"].round(4).to_list()
    table = pd.DataFrame(cols)
    table.index = pd.RangeIndex(1, len(table) + 1, name="rank")
    return table


def clock_cpg_enrichment(importance, clock_cpgs, top_k=500, min_frac_observed=0.5):
    """
    Are each head's top_k CpGs enriched for the CpGs of the original clocks?

    clock_cpgs : {reference clock name: iterable of probe IDs}, e.g. the CpGs
                 with non-zero coefficients in the published Horvath, Hannum
                 and PhenoAge models.

    Universe = CpGs observed in at least min_frac_observed of the samples.
    One-sided hypergeometric test for over-representation.

    Returns
    -------
    Long DataFrame [head, reference, n_universe, n_reference, top_k, overlap,
                    expected, fold_enrichment, p_value]
    """
    rows = []
    for head, df in importance.items():
        universe = df[df["frac_observed"] >= min_frac_observed]
        top      = set(universe.nsmallest(top_k, "rank").index)
        N, k     = len(universe), len(top)
        for ref_name, cpgs in clock_cpgs.items():
            ref     = set(cpgs) & set(universe.index)
            K       = len(ref)
            overlap = len(top & ref)
            expected = k * K / N if N else np.nan
            rows.append({
                "head": head, "reference": ref_name,
                "n_universe": N, "n_reference": K, "top_k": k,
                "overlap": overlap, "expected": expected,
                "fold_enrichment": overlap / expected if expected else np.nan,
                "p_value": float(stats.hypergeom.sf(overlap - 1, N, K, k)) if K else np.nan,
            })
    return pd.DataFrame(rows)

def plot_cpg_enrichment_overview(
    importance,
    clock_cpgs,
    top_k=500,
    min_frac_observed=0.5,
    heads=None,
    references=None,
    output_path=None,
):
    """
    Two panels from integrated-gradients importance:

      left  : enrichment of each head's top_k CpGs for each original clock's
              CpGs (colour = log2 fold enrichment; text = fold, overlap and
              expected overlap, significance stars)
      right : fraction of top_k CpGs shared between every pair of heads

    How differing clock coverage is handled
    ---------------------------------------
    The test universe is the CpGs EpiHydra could use: vocab CpGs observed in
    >= min_frac_observed of the explained samples. Each original clock's CpG
    set is intersected with that universe before testing (K = testable clock
    CpGs), so a clock is never penalised for CpGs outside the 49,158-CpG
    vocab or missing from the data. The coverage table reports, per clock,
    published CpGs -> in vocab -> testable, and the column headers show
    "testable of published".

    Parameters
    ----------
    importance : {head: DataFrame} from integrated_gradients_multiclock()['importance']
    clock_cpgs : {reference clock: iterable of probe IDs (full published list)}
    heads, references : optional display order

    Returns
    -------
    fig, tables with
      'enrichment'     : long table from clock_cpg_enrichment() + coverage columns
      'overlap'        : heads × heads, fraction of top_k CpGs shared
      'coverage'       : per reference clock: n_published, n_in_vocab, n_testable
      'outside_clocks' : per head, fraction of top_k CpGs in none of the clocks
    """
    from matplotlib.patches import Rectangle

    display = {"age": "Chronological", "horvath_age": "Horvath",
               "hannum_age": "Hannum", "phenoage_age": "PhenoAge",
               "horvath": "Horvath", "hannum": "Hannum", "phenoage": "PhenoAge"}

    def name(k):
        return display.get(str(k), display.get(str(k).lower(), _clean(str(k))))

    heads      = list(heads or importance)
    references = list(references or clock_cpgs)
    ref_sets   = {r: set(map(str, clock_cpgs[r])) for r in references}

    # ── Universe and coverage (frac_observed is the same for every head) ─────
    first      = importance[heads[0]]
    vocab_cpgs = set(first.index)
    universe   = set(first.index[first["frac_observed"] >= min_frac_observed])
    coverage = pd.DataFrame([{
        "reference"  : r,
        "n_published": len(s),
        "n_in_vocab" : len(s & vocab_cpgs),
        "n_testable" : len(s & universe),
    } for r, s in ref_sets.items()]).set_index("reference")

    # ── Enrichment (hypergeometric, within the universe) ─────────────────────
    enrichment = clock_cpg_enrichment(
        {h: importance[h] for h in heads}, ref_sets,
        top_k=top_k, min_frac_observed=min_frac_observed,
    ).merge(coverage, left_on="reference", right_index=True)

    # ── Overlap between heads ────────────────────────────────────────────────
    tops = {
        h: set(importance[h][importance[h]["frac_observed"] >= min_frac_observed]
               .nsmallest(top_k, "rank").index)
        for h in heads
    }
    overlap = pd.DataFrame(
        [[len(tops[a] & tops[b]) / top_k for b in heads] for a in heads],
        index=pd.Index(heads, name="head"), columns=heads,
    )
    all_clock_cpgs = set().union(*ref_sets.values()) if ref_sets else set()
    outside = pd.Series({h: len(tops[h] - all_clock_cpgs) / top_k for h in heads},
                        name="frac_top_outside_clocks")

    # ── Matrices for the left panel ──────────────────────────────────────────
    piv = lambda col: enrichment.pivot(index="head", columns="reference",
                                       values=col).loc[heads, references]
    F, O, E, P = piv("fold_enrichment"), piv("overlap"), piv("expected"), piv("p_value")

    def stars(p):
        return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""

    # ── Geometry (mm) ────────────────────────────────────────────────────────
    nh, nr = len(heads), len(references)
    CW_A, CW_B, CH = 15, 11, 7
    LEFT, GAP, TOP, BOTTOM = 20, 22, 14, 4
    W = LEFT + nr * CW_A + GAP + max(nh - 1, 1) * CW_B + 4
    H = TOP + nh * CH + BOTTOM

    def text_color(rgba):
        return "white" if 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] < 0.5 else "#222222"

    with plt.rc_context(_NM_RC):
        fig = plt.figure(figsize=(W * _MM, H * _MM))

        # ---- left: enrichment -------------------------------------------------
        ax_a = fig.add_axes([LEFT / W, BOTTOM / H, nr * CW_A / W, nh * CH / H])
        logf = np.log2(F.to_numpy(dtype=float))
        vmax = max(1.0, np.nanmax(logf)) if np.isfinite(logf).any() else 1.0
        cm_a, norm_a = mpl.colormaps["Reds"], mpl.colors.Normalize(0, vmax)

        for i, h in enumerate(heads):
            for j, r in enumerate(references):
                f = F.loc[h, r]
                if not np.isfinite(f):
                    ax_a.add_patch(Rectangle((j, i), 1, 1, fc="#F2F2F2", ec="white", lw=0.6))
                    continue
                face = cm_a(norm_a(np.clip(np.log2(max(f, 1e-9)), 0, vmax)))
                tc = text_color(face)
                ax_a.add_patch(Rectangle((j, i), 1, 1, fc=face, ec="white", lw=0.6))
                ax_a.text(j + 0.5, i + 0.36, f"{f:.1f}×{stars(P.loc[h, r])}",
                          ha="center", va="center", fontsize=5.5,
                          fontweight="bold", color=tc)
                ax_a.text(j + 0.5, i + 0.74, f"{int(O.loc[h, r])} ({E.loc[h, r]:.1f})",
                          ha="center", va="center", fontsize=4.5, color=tc)

        for j, r in enumerate(references):
            c = coverage.loc[r]
            ax_a.text(j + 0.5, -0.12, f"{name(r)}\n{c.n_testable} of {c.n_published}",
                      ha="center", va="bottom", fontsize=5.5, linespacing=1.15)
        ax_a.set_xlim(0, nr); ax_a.set_ylim(nh, 0)
        ax_a.set_xticks([])
        ax_a.set_yticks(np.arange(nh) + 0.5, [name(h) for h in heads])
        ax_a.tick_params(axis="y", length=0, pad=2)
        for s in ax_a.spines.values():
            s.set_visible(False)
        ax_a.set_title(f"Original clock CpGs in each head's top {top_k}",
                       loc="left", pad=16, fontsize=6.5)

        # ---- right: overlap between heads (lower triangle) -------------------
        if nh > 1:
            ax_b = fig.add_axes([(LEFT + nr * CW_A + GAP) / W, (BOTTOM + CH) / H,
                                 (nh - 1) * CW_B / W, (nh - 1) * CH / H])
            cm_b, norm_b = mpl.colormaps["Blues"], mpl.colors.Normalize(0, 1)
            for i, a in enumerate(heads[1:]):
                for j, b in enumerate(heads[:-1]):
                    if j > i:
                        continue
                    v = overlap.loc[a, b]
                    face = cm_b(norm_b(v))
                    ax_b.add_patch(Rectangle((j, i), 1, 1, fc=face, ec="white", lw=0.6))
                    ax_b.text(j + 0.5, i + 0.5, f"{v:.0%}", ha="center", va="center",
                              fontsize=5.5, color=text_color(face))
            for j, b in enumerate(heads[:-1]):
                ax_b.text(j + 0.5, -0.12, name(b), ha="center", va="bottom",
                          fontsize=5.5, rotation=30, rotation_mode="anchor")
            ax_b.set_xlim(0, nh - 1); ax_b.set_ylim(nh - 1, 0)
            ax_b.set_xticks([])
            ax_b.set_yticks(np.arange(nh - 1) + 0.5, [name(h) for h in heads[1:]])
            ax_b.tick_params(axis="y", length=0, pad=2)
            for s in ax_b.spines.values():
                s.set_visible(False)
            ax_b.set_title(f"Shared top-{top_k} CpGs between heads",
                           loc="left", pad=16 + CH * 0, fontsize=6.5)

    if output_path is not None:
        fig.savefig(output_path)
        print(f"saved {output_path}")

    tables = {"enrichment": enrichment, "overlap": overlap,
              "coverage": coverage, "outside_clocks": outside}
    return fig, tables

def plot_cpg_importance(
    importance,
    clock_cpgs=None,
    heads=None,
    references=None,
    top_k=500,
    min_frac_observed=0.5,
    output_path=None,
):
    """
    CpG importance per clock head: CpGs in no original clock vs the CpGs of
    each original clock, one panel per head.

    Boxes = median and IQR, whiskers = 5th–95th percentile; clock CpGs are
    also shown as points. The dotted line is the importance of the top_k-th
    CpG, so anything above it is in that head's top_k.

    Parameters
    ----------
    importance : {head: DataFrame} from integrated_gradients_multiclock()['importance']
    clock_cpgs : {reference clock: iterable of probe IDs}; None = no clock groups
    heads, references : optional display order
    top_k      : rank cut-off drawn as the dotted line
    min_frac_observed : CpGs observed in fewer explained samples are left out

    Returns
    -------
    fig, summary — per head × CpG group: n, median importance, fraction of the
    group in the top_k, and that group's share of the top_k. CpGs in several
    clocks are assigned to the first clock in `references`.
    """
    display = {"age": "Chronological", "horvath_age": "Horvath",
               "hannum_age": "Hannum", "phenoage_age": "PhenoAge",
               "horvath": "Horvath", "hannum": "Hannum", "phenoage": "PhenoAge"}
    colors  = {"Chronological": "#4D4D4D", "Horvath": "#0072B2",
               "Hannum": "#009E73", "PhenoAge": "#CC79A7"}
    NONE, GREY = "No clock", "#BBBBBB"

    def name(k):
        return display.get(str(k), display.get(str(k).lower(), _clean(str(k))))

    heads      = list(heads or importance)
    clock_cpgs = clock_cpgs or {}
    references = list(references or clock_cpgs)
    ref_sets   = {name(r): set(map(str, clock_cpgs[r])) for r in references}
    groups     = [NONE] + list(ref_sets)

    # ── Per head: sorted importance and clock membership ────────────────────
    ranked, member = {}, {}
    for h in heads:
        df = importance[h]
        v  = (df.loc[df["frac_observed"] >= min_frac_observed, "mean_abs_attr"]
                .dropna().sort_values(ascending=False))
        lab = pd.Series(NONE, index=v.index)
        for g in reversed(list(ref_sets)):                # first reference wins
            lab[v.index.isin(ref_sets[g])] = g
        ranked[h], member[h] = v, lab

    # ── Summary ─────────────────────────────────────────────────────────────
    rows = []
    for h in heads:
        v, lab = ranked[h], member[h]
        in_top = pd.Series(np.arange(1, len(v) + 1) <= top_k, index=v.index)
        for g in groups:
            sel = lab == g
            rows.append({"head": h, "group": g, "n": int(sel.sum()),
                         "median_importance": float(v[sel].median()) if sel.any() else np.nan,
                         "frac_in_top_k": float(in_top[sel].mean()) if sel.any() else np.nan,
                         "share_of_top_k": float((in_top & sel).sum() / min(top_k, len(v)))})
    summary = pd.DataFrame(rows)

    # ── Geometry (mm) ───────────────────────────────────────────────────────
    n = len(heads)
    COL, AX_W, AX_H = 42, 32, 34
    LEFT, TOP, BOTTOM = 14, 7, 14
    W = LEFT + COL * (n - 1) + AX_W + 4
    H = TOP + AX_H + BOTTOM

    all_vals = np.concatenate([ranked[h].to_numpy() for h in heads])
    all_vals = all_vals[all_vals > 0]
    ylim = (all_vals.min() * 0.8, all_vals.max() * 1.6) if all_vals.size else (1e-4, 1)

    with plt.rc_context(_NM_RC):
        fig = plt.figure(figsize=(W * _MM, H * _MM))
        axes = []

        for c, h in enumerate(heads):
            v, lab = ranked[h], member[h]
            ax = fig.add_axes([(LEFT + c * COL) / W, BOTTOM / H, AX_W / W, AX_H / H])
            axes.append(ax)

            for i, g in enumerate(groups):
                d = v[lab == g].to_numpy()
                if d.size == 0:
                    continue
                col = GREY if g == NONE else colors.get(g, "#222222")
                bp = ax.boxplot(d, positions=[i], widths=0.55, whis=(5, 95),
                                showfliers=False, patch_artist=True,
                                medianprops=dict(color="#1A1A1A", lw=0.8),
                                boxprops=dict(lw=0.5, edgecolor="#1A1A1A"),
                                whiskerprops=dict(lw=0.5, color="#1A1A1A"),
                                capprops=dict(lw=0.5, color="#1A1A1A"))
                bp["boxes"][0].set_facecolor(col)
                bp["boxes"][0].set_alpha(0.45 if g == NONE else 0.35)
                if g != NONE:
                    jit = np.random.default_rng(i).uniform(-0.18, 0.18, d.size)
                    ax.scatter(i + jit, d, s=1.5, lw=0, color=col, alpha=0.8,
                               zorder=3, rasterized=True)

            if len(v) >= top_k:
                ax.axhline(v.iloc[top_k - 1], color="#555555", ls=":", lw=0.5, zorder=0)
            ax.set_yscale("log"); ax.set_ylim(ylim)
            ax.set_xticks(range(len(groups)), groups, rotation=30, ha="right")
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.6, len(groups) - 0.4)
            ax.set_title(name(h), color=colors.get(name(h), "#222222"),
                         fontweight="bold", pad=3)

        axes[0].set_ylabel("Mean |attribution| (years)")
        for a in axes[1:]:
            a.set_yticklabels([], minor=True)
            a.set_yticklabels([])

    if output_path is not None:
        fig.savefig(output_path)
        print(f"saved {output_path}")

    return fig, summary

def plot_top_cpgs(
    importance,
    heads=("age",),
    top_n=20,
    clock_cpgs=None,
    gene_names=None,
    min_frac_observed=0.5,
    output_path=None,
):
    """
    Horizontal bar plot of the top_n most important CpGs, one panel per head.

    Bar length = mean |attribution| (years). Bar colour = the original clock
    the CpG belongs to (grey = in no clock). The sign next to each bar is the
    direction of the mean signed attribution: '+' means higher methylation
    than the baseline raises predicted age on average, '–' lowers it.

    Parameters
    ----------
    importance : {head: DataFrame} from integrated_gradients_multiclock()['importance']
    heads      : heads to show, e.g. ("age",) or ("age", "horvath_age", ...)
    top_n      : CpGs per panel
    clock_cpgs : optional {reference clock: iterable of probe IDs} for colouring;
                 CpGs in several clocks take the first clock's colour
    gene_names : optional {probe ID: gene symbol}; shown as "cg… (GENE)"
    min_frac_observed : skip CpGs observed in fewer of the explained samples

    Returns
    -------
    fig, table (head, rank, CpG, gene, mean_abs_attr, mean_attr, clock)
    """
    display = {"age": "Chronological age", "horvath_age": "Horvath",
               "hannum_age": "Hannum", "phenoage_age": "PhenoAge",
               "horvath": "Horvath", "hannum": "Hannum", "phenoage": "PhenoAge"}
    colors  = {"Horvath": "#0072B2", "Hannum": "#009E73", "PhenoAge": "#CC79A7"}
    NONE, GREY = "No clock", "#BBBBBB"

    def name(k):
        return display.get(str(k), display.get(str(k).lower(), _clean(str(k))))

    heads      = list(heads)
    ref_sets   = {name(r): set(map(str, s)) for r, s in (clock_cpgs or {}).items()}
    gene_names = gene_names or {}

    # ── Top CpGs per head ────────────────────────────────────────────────────
    rows = []
    for h in heads:
        df  = importance[h]
        top = (df[df["frac_observed"] >= min_frac_observed]
               .dropna(subset=["mean_abs_attr"])
               .nlargest(top_n, "mean_abs_attr"))
        for r, (cpg, row) in enumerate(top.iterrows(), start=1):
            clock = next((g for g, s in ref_sets.items() if cpg in s), NONE)
            rows.append({"head": h, "rank": r, "CpG": cpg,
                         "gene": gene_names.get(cpg, ""),
                         "mean_abs_attr": row["mean_abs_attr"],
                         "mean_attr": row["mean_attr"], "clock": clock})
    table = pd.DataFrame(rows)

    # ── Geometry (mm) ────────────────────────────────────────────────────────
    n = len(heads)
    BAR_H = 2.6
    LABEL_W = 24 if gene_names else 17          # room for the CpG labels
    AX_W, GAP = 26, 6
    TOP, BOTTOM = 8, 10
    COL = LABEL_W + AX_W + GAP
    W = COL * n - GAP + 4
    H = TOP + top_n * BAR_H + BOTTOM
    xmax = table["mean_abs_attr"].max() * 1.18 if len(table) else 1

    with plt.rc_context(_NM_RC):
        fig = plt.figure(figsize=(W * _MM, H * _MM))
        for c, h in enumerate(heads):
            sub = table[table["head"] == h]
            ax = fig.add_axes([(c * COL + LABEL_W) / W, BOTTOM / H,
                               AX_W / W, top_n * BAR_H / H])
            y = np.arange(len(sub))
            ax.barh(y, sub["mean_abs_attr"], height=0.75,
                    color=[colors.get(k, GREY) for k in sub["clock"]],
                    edgecolor="none")
            for yi, (v, s) in enumerate(zip(sub["mean_abs_attr"], sub["mean_attr"])):
                ax.text(v + xmax * 0.02, yi, "+" if s >= 0 else "–",
                        va="center", ha="left", fontsize=5, color="#555555")

            labels = [f"{cpg} ({g})" if g else cpg
                      for cpg, g in zip(sub["CpG"], sub["gene"])]
            ax.set_yticks(y, labels, fontsize=5)
            ax.set_ylim(top_n - 0.5, -0.5)              # rank 1 at the top
            ax.set_xlim(0, xmax)
            ax.tick_params(axis="y", length=0, pad=1.5)
            ax.set_xlabel("Mean |attribution| (years)")
            ax.set_title(name(h), loc="left", fontweight="bold", pad=3,
                         color={"Chronological age": "#4D4D4D", **colors}.get(name(h), "#222222"))

        if ref_sets:
            from matplotlib.patches import Patch
            present = [g for g in list(ref_sets) + [NONE] if g in set(table["clock"])]
            fig.legend(handles=[Patch(color=colors.get(g, GREY),
                                      label=f"{g} CpG" if g != NONE else "In no clock")
                                for g in present],
                       frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.0),
                       ncol=len(present), fontsize=5, handlelength=1.0,
                       columnspacing=0.8, handletextpad=0.4)

    if output_path is not None:
        fig.savefig(output_path)
        print(f"saved {output_path}")

    return fig, table

# Sequential blues for 1–4 heads (RdBu ramp, includes _SCATTER_FACE)
_HEAD_COLS = ["#92C5DE", "#4393C3", _SCATTER_FACE, "#053061"]


def plot_benchmark(bench, metric="total", ax=None, show_linear=True,
                   title="Inference time", save_path=None, formats=("svg",)):
    """
    Log–log plot of inference time vs number of samples, one line per head count.

    bench  : DataFrame from benchmark_multiclock
    metric : "total" (end-to-end) or "forward" (model call only)
    ax     : existing axes to draw into (e.g. one panel of a multi-panel figure);
             if None, a single 60 × 60 mm panel with 42 × 42 mm axes is created
    """
    col = f"{metric}_median_s"
    table = bench.pivot(index="samples", columns="heads", values=col).sort_index()

    with plt.rc_context({**_NM_RC, "mathtext.default": "regular"}):
        if ax is None:
            fig = plt.figure(figsize=(_PANEL_MM * _MM, _PANEL_MM * _MM))
            ax = fig.add_axes([_LEFT_MM / _PANEL_MM, _BOTTOM_MM / _PANEL_MM,
                               _AX_MM / _PANEL_MM, _AX_MM / _PANEL_MM])
        else:
            fig = ax.figure

        for i, k in enumerate(table.columns):
            ax.plot(table.index, table[k], color=_HEAD_COLS[i % len(_HEAD_COLS)],
                    marker="o", ms=2, mew=0, label=str(k), zorder=3)

        if show_linear:
            # Ideal linear scaling, anchored at the largest-n point of the max-head line
            n_max = table.index.max()
            t_max = table[table.columns.max()].loc[n_max]
            n = table.index.values
            ax.plot(n, t_max * n / n_max, ls=(0, (3, 2)), lw=0.5,
                    color=_REG_COL, label="Linear", zorder=2)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=10))
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="minor", width=0.4, length=1.2)

        ax.set_xlabel("Samples (n)")
        ax.set_ylabel("Inference time (s)")
        if title:
            ax.set_title(title, loc="left", pad=4)

        ax.legend(title="Heads", frameon=False, loc="upper left",
                  handlelength=1.6, handletextpad=0.4, borderaxespad=0.2,
                  labelspacing=0.3, title_fontsize=5.5)

        _save(fig, save_path, formats)
    return fig, ax

    def plot_clock_scaling(bench, n=1000, metric="total", ax=None,
                           title="Cost per added clock", save_path=None, formats=("svg",)):
        col = f"{metric}_median_s"
        sub = bench[bench["samples"] == n].sort_values("heads")
        k   = sub["heads"].values
        t1  = sub.loc[sub["heads"] == 1, col].item()
    
        with plt.rc_context({**_NM_RC, "mathtext.default": "regular"}):
            if ax is None:
                fig = plt.figure(figsize=(_PANEL_MM * _MM, _PANEL_MM * _MM))
                ax = fig.add_axes([_LEFT_MM / _PANEL_MM, _BOTTOM_MM / _PANEL_MM,
                                   _AX_MM / _PANEL_MM, _AX_MM / _PANEL_MM])
            else:
                fig = ax.figure
    
            ax.plot(k, sub[col], color=_SCATTER_FACE, marker="o", ms=2, mew=0,
                    label="Shared backbone (measured)", zorder=3)
            ax.plot(k, t1 * k, color=_IDENTITY_COL, marker="o", ms=2, mew=0,
                    ls=(0, (3, 2)), label="Separate models (projected)", zorder=2)
    
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            ax.set_xticks(k); ax.set_xticklabels([str(v) for v in k])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
            ax.set_xlabel("Clocks (n)")
            ax.set_ylabel(f"Inference time, {n:,} samples (s)")
            if title:
                ax.set_title(title, loc="left", pad=4)
            ax.legend(frameon=False, loc="upper left", handlelength=1.6,
                      handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)
            _save(fig, save_path, formats)
        return fig, ax