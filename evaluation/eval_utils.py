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

import matplotlib.pyplot as plt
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


from epihydra import AgePredictor, MultiClockPredictor, load_backbone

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
                    num_heads=4, dropout=0.1):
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

    model.load_state_dict(load_clock_state(ckpt, head_path, clock, device))
    model.eval()
    return model


def build_multiclock_model(model_path, vocab, pretrain_config, device, *,
                           ckpt, head_path, clock_names,
                           num_heads=4, dropout=0.1):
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


@torch.no_grad()
def predict_multiclock(model, loader, scalers, device, clock_names,
                        mask_frac=0.0, remove_ids=None, seed=None, impute_ref=None):
    """
    One backbone forward pass per batch, fanned out to every clock head.

    Parameters
    ----------
    loader     : unshuffled DataLoader (see ordered_loader)
    mask_frac  : extra fraction of observed CpGs to mask (missing-feature tests)
    seed       : torch seed for the extra masking, so fractions are comparable
    impute_ref : optional tensor from reference_by_token(). If given, every missing
                 CpG (masked -1 or originally missing -2) is replaced by its
                 reference beta before the forward pass, i.e. the same per-CpG
                 imputation the linear clocks receive. CpGs without a reference
                 value stay missing.

    Returns
    -------
    DataFrame indexed by sample ID with '<clock>_pred' / '<clock>_true' columns.
    """
    model.eval()
    if seed is not None:
        torch.manual_seed(seed)
    if remove_ids is not None:
        remove_ids = torch.as_tensor(remove_ids, dtype=torch.long, device=device)

    preds  = {n: [] for n in clock_names}
    truths = {n: [] for n in clock_names}

    batch_ids = []
    for gene_ids, _, target_vals, ages, _, _, ids in loader:
        batch_ids.extend(ids)
        gene_ids = gene_ids.to(device)
        values   = _apply_masking(gene_ids, target_vals.to(device), model.pad_id,
                                  frac=mask_frac, remove_ids=remove_ids)

        if impute_ref is not None:
            fill    = impute_ref[gene_ids]                       # reference beta per position
            missing = values.lt(0) & gene_ids.ne(model.pad_id)   # masked (-1) or missing (-2)
            missing[:, 0] = False                                # never touch <cls>
            values  = torch.where(missing & ~torch.isnan(fill), fill, values)

        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(gene_ids, values, clock_names=clock_names)

        for name in clock_names:
            p = out[name].float().cpu().numpy().reshape(-1, 1)
            preds[name].append(scalers[name].inverse_transform(p).ravel())
            truths[name].append(ages[name].numpy())

    columns = {}
    for name in clock_names:
        columns[f"{name}_pred"] = np.concatenate(preds[name])
        columns[f"{name}_true"] = np.concatenate(truths[name])
    return pd.DataFrame(columns, index=pd.Index(batch_ids, name="ID"))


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
    "font.sans-serif"    : ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size"          : 7,
    "axes.titlesize"     : 8,
    "axes.labelsize"     : 7,
    "xtick.labelsize"    : 6,
    "ytick.labelsize"    : 6,
    "legend.fontsize"    : 6,
    "axes.linewidth"     : 0.75,
    "xtick.major.width"  : 0.75,
    "ytick.major.width"  : 0.75,
    "xtick.major.size"   : 3,
    "ytick.major.size"   : 3,
    "lines.linewidth"    : 1.0,
    "axes.spines.top"    : False,
    "axes.spines.right"  : False,
    "figure.dpi"         : 300,
    "savefig.dpi"        : 300,
    "savefig.bbox"       : "tight",
    "savefig.pad_inches" : 0.02,
}
_MM = 1 / 25.4                    # mm → inches (NM single column = 89 mm)

_SCATTER_FACE = "#2166AC"
_SCATTER_EDGE = "#1a1a1a"
_IDENTITY_COL = "#D6604D"
_REG_COL      = "#4D4D4D"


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

def plot_predictions(labels, preds, clock=DEFAULT_CLOCK, ax=None,
                     save_path=None, fig_width_mm=89):
    """Single-clock predicted vs. target scatter (notebook 01)."""
    target = "chronological age" if clock == DEFAULT_CLOCK else _clean(clock)
    with plt.rc_context(_NM_RC):
        if ax is None:
            w = fig_width_mm * _MM
            _, ax = plt.subplots(figsize=(w, w), constrained_layout=True)
        stats = _scatter_panel(ax, labels, preds,
                               xlabel=f"True {target} (years)",
                               ylabel="Predicted age (years)",
                               title=_clean(clock))
    _save(ax.figure, save_path)
    return ax, stats


def plot_clock_panels(predictions, clock, chron_clock=DEFAULT_CLOCK,
                      save_path=None, fig_width_mm=89):
    """
    Two-panel figure for one clock:
      A — predicted <clock> vs. true <clock>
      B — predicted <clock> vs. chronological age

    Returns
    -------
    fig, (ax_a, ax_b), {"pred_vs_true": stats, "pred_vs_chron": stats}
    """
    cols = [f"{clock}_pred", f"{clock}_true", f"{chron_clock}_true"]
    df   = predictions[cols].dropna()
    if len(df) < 2:
        raise ValueError(f"Fewer than 2 samples with all of {cols} present.")

    label = _clean(clock)
    w     = fig_width_mm * _MM

    with plt.rc_context(_NM_RC):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(w * 2, w * 0.52),
                                         constrained_layout=True)
        stats_a = _scatter_panel(
            ax_a, df[f"{clock}_true"], df[f"{clock}_pred"],
            xlabel=f"True {label} (years)", ylabel=f"Predicted {label} (years)",
            title=f"A   Predicted vs. true {label}",
        )
        stats_b = _scatter_panel(
            ax_b, df[f"{chron_clock}_true"], df[f"{clock}_pred"],
            xlabel="Chronological age (years)", ylabel=f"Predicted {label} (years)",
            title=f"B   Predicted {label} vs. chronological age",
        )

    _save(fig, save_path)
    return fig, (ax_a, ax_b), {"pred_vs_true": stats_a, "pred_vs_chron": stats_b}


def plot_all_clock_panels(predictions, clock_names, chron_clock=DEFAULT_CLOCK,
                          save_dir=None, fig_width_mm=89):
    """plot_clock_panels for every clock except chron_clock. Returns {clock: result}."""
    results = {}
    for clock in (c for c in clock_names if c != chron_clock):
        try:
            results[clock] = plot_clock_panels(
                predictions, clock, chron_clock=chron_clock,
                save_path=Path(save_dir) / clock if save_dir else None,
                fig_width_mm=fig_width_mm,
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


_GROUP_COLS = ("#92C5DE", "#F4A582")
# Measured vs predicted, used in panels c and d.
_SOURCE_COLS = {"measured": "#2166AC", "predicted": "#D6604D"}
_CLOCK_COLS = ("#2166AC", "#D6604D", "#4DAF4A", "#984EA3", "#FF7F00", "#A65628")


from scipy import stats

def plot_clock_application_discrimination(
    df: pd.DataFrame,
    group_col: str = "hivstatus",
    positive_label: str = "Positive",
    chronological_col: str = "age_true",
    clocks: dict | None = None,
    acceleration: str = "residual",
    n_boot: int = 500,
    random_state: int = 0,
    title: str | None = None,
    output_path: str | Path | None = None,
):
    """Compare measured and predicted epigenetic clocks as group discriminators."""

    _CLOCK_DISPLAY = {
        "phenoage": "PhenoAge",
        "grimage": "GrimAge",
        "dunedinpace": "DunedinPACE",
        "pcphenoage": "PC-PhenoAge",
        "pcgrimage": "PC-GrimAge",
        "skinblood": "Skin & blood",
    }

    if acceleration not in {"residual", "difference"}:
        raise ValueError("acceleration must be 'residual' or 'difference'")

    data = df.copy()

    if data.index.name is not None and group_col not in data.columns:
        data = data.reset_index()

    for required in (group_col, chronological_col):
        if required not in data.columns:
            raise KeyError(f"Column '{required}' not found in the table.")

    data = data[data[group_col].notna()].copy()
    data[group_col] = data[group_col].astype(str).str.strip()

    levels = sorted(data[group_col].unique())

    if len(levels) != 2:
        raise ValueError(
            f"'{group_col}' must have exactly two levels, found: {levels}"
        )

    if positive_label not in levels:
        raise ValueError(
            f"positive_label '{positive_label}' not in {levels}"
        )

    negative_label = next(l for l in levels if l != positive_label)
    ordered_levels = [negative_label, positive_label]
    is_positive = (data[group_col] == positive_label).to_numpy()

    # ---- identify clocks -----------------------------------------------
    if clocks is None:
        clocks = {}

        for column in data.columns:
            if not column.endswith("_age_pred"):
                continue

            prefix = column[:-len("_age_pred")]

            if f"{prefix}_age_true" not in data.columns:
                continue

            display = _CLOCK_DISPLAY.get(
                prefix.lower().replace("_", ""),
                prefix.replace("_", " ").title()
            )

            clocks[display] = prefix

        clocks.pop("", None)

    if not clocks:
        raise ValueError(
            "No <clock>_age_pred / <clock>_age_true column pairs found."
        )

    chronological = data[chronological_col].to_numpy(dtype=float)

    # ---- calculate age acceleration -----------------------------------
    def accelerate(values: np.ndarray) -> np.ndarray:
        if acceleration == "difference":
            return values - chronological

        ok = np.isfinite(values) & np.isfinite(chronological)
        out = np.full_like(values, np.nan, dtype=float)

        if ok.sum() < 3:
            return out

        slope, intercept = np.polyfit(
            chronological[ok], values[ok], 1
        )

        out[ok] = values[ok] - (
            slope * chronological[ok] + intercept
        )

        return out

    # ---- statistical summary -------------------------------------------
    def summarise(accel: np.ndarray, clock: str, source: str) -> dict:
        ok = np.isfinite(accel)

        a = accel[ok & is_positive]
        b = accel[ok & ~is_positive]

        row = {
            "clock": clock,
            "source": source,
            f"n_{negative_label}": int(b.size),
            f"n_{positive_label}": int(a.size),
            f"median_{negative_label}": (
                float(np.median(b)) if b.size else np.nan
            ),
            f"median_{positive_label}": (
                float(np.median(a)) if a.size else np.nan
            ),
        }

        if a.size < 2 or b.size < 2:
            row.update(
                p_value=np.nan,
                cohens_d=np.nan,
                auc=np.nan,
                auc_lo=np.nan,
                auc_hi=np.nan,
            )
            return row

        row["p_value"] = float(
            stats.mannwhitneyu(
                a, b, alternative="two-sided"
            )[1]
        )

        pooled = np.sqrt(
            (
                (a.size - 1) * a.var(ddof=1)
                + (b.size - 1) * b.var(ddof=1)
            ) / (a.size + b.size - 2)
        )

        row["cohens_d"] = (
            float((a.mean() - b.mean()) / pooled)
            if pooled else np.nan
        )

        labels = is_positive[ok].astype(int)
        scores = accel[ok]

        row["auc"] = float(
            roc_auc_score(labels, scores)
        )

        if n_boot:
            rng_boot = np.random.default_rng(random_state)
            boots = []

            for _ in range(n_boot):
                idx = rng_boot.integers(
                    0, labels.size, labels.size
                )

                if labels[idx].min() == labels[idx].max():
                    continue

                boots.append(
                    roc_auc_score(labels[idx], scores[idx])
                )

            if boots:
                row["auc_lo"], row["auc_hi"] = (
                    float(np.percentile(boots, 2.5)),
                    float(np.percentile(boots, 97.5)),
                )
            else:
                row["auc_lo"] = row["auc_hi"] = np.nan

        else:
            row["auc_lo"] = row["auc_hi"] = np.nan

        return row

    # ---- calculate all clock statistics -------------------------------
    accel_by = {}
    rows = []

    for clock, prefix in clocks.items():
        for source, suffix in (
            ("measured", "_age_true"),
            ("predicted", "_age_pred"),
        ):
            values = data[f"{prefix}{suffix}"].to_numpy(dtype=float)
            accel = accelerate(values)

            accel_by[(clock, source)] = accel
            rows.append(summarise(accel, clock, source))

    stats_table = pd.DataFrame(rows)

    # ---- figure --------------------------------------------------------
    clock_names = list(clocks)

    with mpl.rc_context(_NM_RC):

        fig, axes = plt.subplots(
            1, 3,
            figsize=(183 * _MM, 90 * _MM),
            gridspec_kw={
                "width_ratios": [1.15, 1.15, 0.95],
                "wspace": 0.48,
            },
        )

        ax_a, ax_b, ax_c = axes
        rng = np.random.default_rng(random_state)

        # ---- boxplot panels --------------------------------------------
        def panel_box(ax, source, label):

            width = 0.32

            for i, clock in enumerate(clock_names):

                accel = accel_by[(clock, source)]

                for j, level in enumerate(ordered_levels):

                    mask = np.isfinite(accel) & (
                        data[group_col].to_numpy() == level
                    )

                    values = accel[mask]

                    if values.size == 0:
                        continue

                    pos = i + (j - 0.5) * width * 1.15

                    bp = ax.boxplot(
                        values,
                        positions=[pos],
                        widths=width,
                        showfliers=False,
                        patch_artist=True,
                        medianprops=dict(
                            color=_SCATTER_EDGE,
                            linewidth=0.9
                        ),
                        boxprops=dict(
                            linewidth=0.6,
                            edgecolor=_SCATTER_EDGE
                        ),
                        whiskerprops=dict(
                            linewidth=0.6,
                            color=_SCATTER_EDGE
                        ),
                        capprops=dict(
                            linewidth=0.6,
                            color=_SCATTER_EDGE
                        ),
                    )

                    bp["boxes"][0].set_facecolor(_GROUP_COLS[j])
                    bp["boxes"][0].set_alpha(0.85)

                    jitter = rng.uniform(
                        -width * 0.28,
                        width * 0.28,
                        values.size
                    )

                    ax.scatter(
                        pos + jitter,
                        values,
                        s=1.2,
                        linewidths=0.2,
                        facecolor="white",
                        edgecolor=_SCATTER_EDGE,
                        alpha=0.55,
                        zorder=3,
                    )

            # Shared annotation height
            finite = np.concatenate([
                accel_by[(c, source)][
                    np.isfinite(accel_by[(c, source)])
                ]
                for c in clock_names
            ]) if clock_names else np.array([0.0])

            lo, hi = (
                (finite.min(), finite.max())
                if finite.size else (0.0, 1.0)
            )

            span = hi - lo or 1.0
            y_text = hi + span * 0.06

            ax.set_ylim(
                lo - span * 0.08,
                hi + span * 0.26
            )

            for i, clock in enumerate(clock_names):

                row = stats_table[
                    (stats_table.clock == clock)
                    & (stats_table.source == source)
                ].iloc[0]

                if np.isfinite(row.p_value):
                    ax.text(
                        i,
                        y_text,
                        _p_text(row.p_value),
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        color=_REG_COL,
                    )

            ax.axhline(
                0,
                color=_REG_COL,
                linewidth=0.6,
                linestyle=(0, (3, 2)),
                zorder=0,
            )

            ax.set_xticks(range(len(clock_names)))

            ax.set_xticklabels(
                clock_names,
                rotation=25,
                ha="right",
                fontsize=7,
            )

            ax.set_xlim(
                -0.6,
                len(clock_names) - 0.4
            )

            ax.tick_params(
                axis="both",
                labelsize=7,
                width=0.7
            )

            ax.set_title(
                label,
                loc="left",
                fontweight="bold",
                fontsize=8,
                pad=7,
            )

            # One shared y-axis label for the two boxplot panels
            if source == "measured":
                ax.set_ylabel(
                    "Age acceleration (years)",
                    fontsize=8,
                    labelpad=4,
                )
            else:
                ax.set_ylabel("")

        panel_box(ax_a, "measured", "a   Measured clocks")
        panel_box(ax_b, "predicted", "b   Predicted clocks")

        # ---- group legend ----------------------------------------------
        handles = [
            Patch(
                facecolor=_GROUP_COLS[j],
                edgecolor=_SCATTER_EDGE,
                linewidth=0.6,
                label=(
                    f"{level} "
                    f"(n={int((data[group_col] == level).sum())})"
                ),
            )
            for j, level in enumerate(ordered_levels)
        ]

        fig.legend(
            handles=handles,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            fontsize=7,
            handlelength=1.1,
            columnspacing=1.5,
            handletextpad=0.5,
        )

        # ---- panel c: AUC ----------------------------------------------
        width = 0.34

        for j, source in enumerate(("measured", "predicted")):

            sub = (
                stats_table[
                    stats_table.source == source
                ].set_index("clock")
            )

            xs = (
                np.arange(len(clock_names))
                + (j - 0.5) * width * 1.1
            )

            vals = [
                sub.loc[c, "auc"]
                for c in clock_names
            ]

            ax_c.bar(
                xs,
                vals,
                width=width,
                color=_SOURCE_COLS[source],
                alpha=0.9,
                edgecolor=_SCATTER_EDGE,
                linewidth=0.6,
                label=source.title(),
            )

            lo = np.array([
                sub.loc[c, "auc_lo"]
                for c in clock_names
            ], dtype=float)

            hi = np.array([
                sub.loc[c, "auc_hi"]
                for c in clock_names
            ], dtype=float)

            if np.isfinite(lo).any():

                err = np.vstack([
                    np.array(vals) - lo,
                    hi - np.array(vals)
                ])

                ax_c.errorbar(
                    xs,
                    vals,
                    yerr=np.abs(err),
                    fmt="none",
                    ecolor=_SCATTER_EDGE,
                    elinewidth=0.6,
                    capsize=2,
                    capthick=0.6,
                )

        ax_c.axhline(
            0.5,
            color=_REG_COL,
            linewidth=0.6,
            linestyle=(0, (3, 2)),
        )

        ax_c.set_xticks(range(len(clock_names)))

        ax_c.set_xticklabels(
            clock_names,
            rotation=25,
            ha="right",
            fontsize=7,
        )

        ax_c.set_xlim(
            -0.6,
            len(clock_names) - 0.4
        )

        ax_c.set_ylim(0, 1)

        ax_c.set_ylabel(
            "AUC",
            fontsize=8,
            labelpad=4,
        )

        ax_c.tick_params(
            axis="both",
            labelsize=7,
            width=0.7,
        )

        ax_c.set_title(
            "c   Discrimination",
            loc="left",
            fontweight="bold",
            fontsize=8,
            pad=7,
        )

        ax_c.legend(
            frameon=False,
            loc="upper right",
            fontsize=7,
            handlelength=1.1,
            handletextpad=0.4,
        )

        # ---- final layout ----------------------------------------------
        if title:
            fig.suptitle(
                title,
                fontsize=9,
                fontweight="bold",
                y=0.99,
            )

        fig.subplots_adjust(
            left=0.09,
            right=0.99,
            bottom=0.22,
            top=0.82,
        )

        if output_path is not None:

            output_path = Path(output_path)
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            fig.savefig(
                output_path,
                dpi=600,
                bbox_inches="tight",
                pad_inches=0.03,
            )

            print(f"saved {output_path}")

    return fig, stats_table


def _p_text(p: float) -> str:
    """Format a p value the way a figure panel wants it."""
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "P < 0.001"
    return f"P = {p:.3f}" if p < 0.01 else f"P = {p:.2f}"


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


def plot_clock_art_trajectories(
    df,
    x_col="time_since_ART",
    subject_col="ID_raw",
    age_col="chron_age",
    clocks=("Horvath", "Hannum", "PhenoAge"),
    acceleration="difference",
    n_boot=500,
    figsize=(183, 125),
    xlim=(-20, 20),
    output_path=None,
    random_state=42,
):
    """
    Plot longitudinal epigenetic age acceleration around ART initiation.

    Layout
    ------
    Row 1: Measured clocks (_age_true)
    Row 2: Predicted clocks (_age_pred)

    Individual trajectories are shown in grey.
    LOWESS trend and 95% confidence interval are shown in blue.

    Parameters
    ----------
    df : pd.DataFrame
        Longitudinal dataset, one row per sample.

    x_col : str
        Time relative to ART initiation, in years.

    subject_col : str
        Participant identifier.

    age_col : str
        Chronological age column.

    clocks : tuple
        Clock names to plot.

    acceleration : str
        "difference": clock age - chronological age.
        "residual": residuals from regression of clock age on age.

    n_boot : int
        Bootstrap iterations for LOWESS confidence intervals.

    figsize : tuple
        Figure dimensions in mm.

    xlim : tuple or None
        X-axis limits.

    output_path : str or Path
        Optional output filename.
    """

    # ---------------------------------------------------------------
    # Column mappings
    # ---------------------------------------------------------------

    clock_prefixes = {
        "Horvath": "horvath",
        "Hannum": "hannum",
        "PhenoAge": "phenoage",
    }

    if acceleration not in {"difference", "residual"}:
        raise ValueError(
            "acceleration must be 'difference' or 'residual'"
        )

    # ---------------------------------------------------------------
    # Validate and prepare data
    # ---------------------------------------------------------------

    data = df.copy()

    required = [x_col, subject_col, age_col]

    for clock in clocks:
        if clock not in clock_prefixes:
            raise ValueError(f"Unknown clock: {clock}")

        prefix = clock_prefixes[clock]

        required.extend([
            f"{prefix}_age_true",
            f"{prefix}_age_pred",
        ])

    missing = [c for c in required if c not in data.columns]

    if missing:
        raise KeyError(f"Missing columns: {missing}")

    for col in [x_col, age_col]:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.dropna(
        subset=[x_col, subject_col, age_col]
    ).copy()

    # ---------------------------------------------------------------
    # Calculate EAA for each clock
    # ---------------------------------------------------------------

    eaa_columns = {}

    for clock in clocks:

        prefix = clock_prefixes[clock]

        for source, suffix in [
            ("measured", "_age_true"),
            ("predicted", "_age_pred"),
        ]:

            value_col = f"{prefix}{suffix}"
            eaa_col = f"{prefix}_{source}_EAA"

            values = pd.to_numeric(
                data[value_col], errors="coerce"
            )

            if acceleration == "difference":

                data[eaa_col] = values - data[age_col]

            else:

                valid = (
                    values.notna()
                    & data[age_col].notna()
                )

                residuals = np.full(
                    len(data), np.nan, dtype=float
                )

                if valid.sum() >= 3:

                    slope, intercept = np.polyfit(
                        data.loc[valid, age_col],
                        values[valid],
                        1,
                    )

                    residuals[valid.to_numpy()] = (
                        values[valid].to_numpy()
                        - (
                            slope * data.loc[valid, age_col].to_numpy()
                            + intercept
                        )
                    )

                data[eaa_col] = residuals

            eaa_columns[(clock, source)] = eaa_col

    # ---------------------------------------------------------------
    # Figure
    # ---------------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(
            figsize[0] / 25.4,
            figsize[1] / 25.4,
        ),
        sharex=True,
    )

    colors = {
        "individual": "#B8B8B8",
        "smooth": "#36A9D6",
        "zero": "#555555",
    }

    row_sources = [
        ("measured", "_true"),
        ("predicted", "_pred"),
    ]

    # ---------------------------------------------------------------
    # Plot each clock
    # ---------------------------------------------------------------

    for row_idx, (source, suffix) in enumerate(row_sources):

        for col_idx, clock in enumerate(clocks):

            ax = axes[row_idx, col_idx]

            eaa_col = eaa_columns[(clock, source)]

            plot_data = data[
                [subject_col, x_col, eaa_col]
            ].copy()

            plot_data = plot_data.dropna(
                subset=[x_col, eaa_col]
            )

            # -------------------------------------------------------
            # Individual trajectories
            # -------------------------------------------------------

            for _, subject_data in plot_data.groupby(
                subject_col, sort=False
            ):

                subject_data = subject_data.sort_values(x_col)

                if len(subject_data) < 2:
                    continue

                ax.plot(
                    subject_data[x_col],
                    subject_data[eaa_col],
                    color=colors["individual"],
                    linewidth=0.45,
                    alpha=0.55,
                    zorder=1,
                )

            # -------------------------------------------------------
            # LOWESS trend and 95% CI
            # -------------------------------------------------------

            if len(plot_data) >= 5:

                sns.regplot(
                    data=plot_data,
                    x=x_col,
                    y=eaa_col,
                    lowess=True,
                    scatter=False,
                    ci=95,
                    n_boot=n_boot,
                    color=colors["smooth"],
                    line_kws={
                        "linewidth": 1.6,
                        "zorder": 3,
                    },
                    ax=ax,
                    seed=random_state,
                )

            # -------------------------------------------------------
            # ART initiation and zero reference
            # -------------------------------------------------------

            ax.axvline(
                0,
                color=colors["zero"],
                linestyle="--",
                linewidth=0.7,
                alpha=0.8,
                zorder=2,
            )

            ax.axhline(
                0,
                color=colors["zero"],
                linestyle=":",
                linewidth=0.5,
                alpha=0.6,
                zorder=0,
            )

            # -------------------------------------------------------
            # Titles
            # -------------------------------------------------------

            panel_letter = (
                chr(65 + col_idx)
                if row_idx == 0
                else chr(68 + col_idx)
            )

            source_label = (
                "Measured"
                if source == "measured"
                else "Predicted"
            )

            ax.set_title(
                f"{panel_letter}  {clock} ({source_label})",
                loc="left",
                fontsize=8,
                fontweight="bold",
                pad=5,
            )

            # -------------------------------------------------------
            # Axes formatting
            # -------------------------------------------------------

            ax.set_ylabel(
                "EAA (years)",
                fontsize=7,
            )

            if row_idx == 1:

                ax.set_xlabel(
                    "Time since start of ART (years)",
                    fontsize=7,
                )

            else:

                ax.set_xlabel("")

            ax.tick_params(
                axis="both",
                labelsize=6.5,
                width=0.6,
                length=2.5,
            )

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            ax.spines["left"].set_linewidth(0.6)
            ax.spines["bottom"].set_linewidth(0.6)

            ax.grid(False)

            if xlim is not None:
                ax.set_xlim(xlim)

    # ---------------------------------------------------------------
    # Final layout
    # ---------------------------------------------------------------

    fig.subplots_adjust(
        left=0.09,
        right=0.99,
        bottom=0.10,
        top=0.94,
        wspace=0.35,
        hspace=0.42,
    )

    if output_path is not None:

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            output_path,
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.03,
        )

        print(f"Saved: {output_path}")

    return fig, axes, data

