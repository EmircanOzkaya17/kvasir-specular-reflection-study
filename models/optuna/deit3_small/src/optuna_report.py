"""Optuna arama raporu, son eğitim seçimi ve <model_key>_optuna.json sonuç dosyası.

- results/optuna/ altına trials.csv, study_summary.json ve 08-11 grafikleri (scripts/tune.py --step report ve
  --step search sonunda). Arama bitmemişken de çalışır; o durumda rapor kısmi olarak işaretlenir.
- Son eğitim (scripts/tune.py --step final): aday klasörleri, seçim kuralı, outputs/fold<id>/final_selection.json ve
  results/optuna/12_son_egitim_top3.png. Seçim yalnızca doğrulama setine bakar.
- scripts/test.py'nin yazdığı <model_key>_optuna.json: src/report.py'deki build_no_optuna_payload yapısının aynısı
  + search_settings_hash + optuna bölümü (src/report.py değişmez; aşama 1 ile byte düzeyinde aynıdır).

Test seti bu modülde hiç kullanılmaz. Grafikler matplotlib ile, src/report.py'deki stil ve palet sabitleriyle
çizilir (plotly kullanılmaz).

Bu dosya üç model klasöründe birebir aynıdır (aynı grafikler, aynı dosya adları, aynı şema).
"""

from __future__ import annotations

import csv
import math
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import optuna
from optuna.trial import FrozenTrial, TrialState

from .config import SEARCH_PARAMS, Config
from .report import _STYLE, INK, INK_2, MUTED, SERIES, SURFACE, _clean, _save, plt, read_train_log
from .search import FINISHED_STATES, format_params, last_reported, study_name, trial_value
from .utils import environment_summary, now_iso, write_json

OPTUNA_RESULTS_DIRNAME = "optuna"
TRIALS_CSV_FILENAME = "trials.csv"
STUDY_SUMMARY_FILENAME = "study_summary.json"
STUDY_SUMMARY_SCHEMA = "kvasir_optuna_study/v1"
FIG_HISTORY = "08_optuna_gecmis.png"
FIG_INTERMEDIATE = "09_optuna_ara_degerler.png"
FIG_PARAMS = "10_optuna_parametreler.png"
FIG_IMPORTANCE = "11_optuna_onem.png"
IMPORTANCE_SEED = 0  # fANOVA rastgele ormanı için tohum (yalnızca rapor)

PARAM_LABELS = {"lr": "lr (öğrenme oranı)", "weight_decay": "weight_decay", "label_smoothing": "label_smoothing",
                "drop_path_rate": "drop_path_rate"}
STATE_LABELS = {"COMPLETE": "COMPLETE", "PRUNED": "PRUNED (son bildirilen değer)", "UNSTABLE": "kararsız (PRUNED)"}
TOP_COLORS = (SERIES[1], SERIES[2], SERIES[6])  # ilk 3 COMPLETE deneme (sıra 1, 2, 3)
UNSTABLE_COLOR = SERIES[7]

TRIALS_CSV_COLUMNS = (
    "number", "state", "unstable", "value", "last_reported_value",
    *(f"params_{p}" for p in SEARCH_PARAMS),
    "best_epoch", "epochs_reported", "seconds", "cuda_max_memory_allocated_gb", "retry_of_trial",
    "datetime_start", "datetime_complete", "duration_s",
)


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------


def top_complete(trials: Sequence[FrozenTrial], k: int) -> list[FrozenTrial]:
    """Değere göre ilk k COMPLETE deneme (azalan değer; eşitlikte küçük deneme numarası)."""
    complete = [t for t in trials if t.state == TrialState.COMPLETE and t.value is not None]
    return sorted(complete, key=lambda t: (-float(t.value), t.number))[:k]


def _is_unstable(t: FrozenTrial) -> bool:
    return bool(t.user_attrs.get("unstable"))


def _duration_s(t: FrozenTrial) -> float | None:
    return round(t.duration.total_seconds(), 1) if t.duration is not None else None


def _trial_record(t: FrozenTrial) -> dict[str, Any]:
    return {
        "number": t.number,
        "state": t.state.name,
        "unstable": _is_unstable(t),
        "value": float(t.value) if t.value is not None else None,
        "last_reported_value": last_reported(t),
        "params": {k: t.params[k] for k in SEARCH_PARAMS if k in t.params},
        "best_epoch": t.user_attrs.get("best_epoch"),
        "epochs_reported": len(t.intermediate_values),
        "seconds": t.user_attrs.get("seconds"),
        "cuda_max_memory_allocated_gb": t.user_attrs.get("cuda_max_memory_allocated_gb"),
        "retry_of_trial": t.system_attrs.get("failed_trial"),
        "datetime_start": t.datetime_start.isoformat(timespec="seconds") if t.datetime_start else None,
        "datetime_complete": t.datetime_complete.isoformat(timespec="seconds") if t.datetime_complete else None,
        "duration_s": _duration_s(t),
    }


def write_trials_csv(path: Path, trials: Sequence[FrozenTrial]) -> Path:
    """Deneme başına bir satır (trials_dataframe'in sütun adlarıyla uyumlu; pandas gerekmez)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TRIALS_CSV_COLUMNS)
        w.writeheader()
        for t in trials:
            r = _trial_record(t)
            row = {k: r.get(k) for k in TRIALS_CSV_COLUMNS if not k.startswith("params_")}
            for p in SEARCH_PARAMS:
                row[f"params_{p}"] = r["params"].get(p)
            w.writerow({k: ("" if v is None else (f"{v:.10g}" if isinstance(v, float) else v)) for k, v in row.items()})
    return path


def compute_importance(study: optuna.Study) -> dict[str, Any]:
    """fANOVA ile parametre önemleri (yalnızca COMPLETE denemeler). Yetersizse nedeni döner."""
    complete = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    if len(complete) < 2:
        return {"values": None, "n_trials_used": len(complete), "reason": "en az 2 COMPLETE deneme gerekir"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            imp = optuna.importance.get_param_importances(
                study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=IMPORTANCE_SEED))
    except (RuntimeError, ValueError) as e:  # ör. bütün denemelerde aynı değer
        return {"values": None, "n_trials_used": len(complete), "reason": f"{type(e).__name__}: {e}"}
    return {"values": {k: float(v) for k, v in imp.items()}, "n_trials_used": len(complete),
            "evaluator": f"FanovaImportanceEvaluator(seed={IMPORTANCE_SEED})", "reason": None}


# ---------------------------------------------------------------------------
# Grafikler
# ---------------------------------------------------------------------------


def _state_style(t: FrozenTrial) -> dict[str, Any]:
    if _is_unstable(t):
        return {"marker": "x", "color": UNSTABLE_COLOR, "s": 30, "linewidths": 1.3}
    if t.state == TrialState.PRUNED:
        return {"marker": "o", "facecolors": "none", "edgecolors": MUTED, "s": 30, "linewidths": 1.1}
    return {"marker": "o", "color": SERIES[0], "s": 30, "linewidths": 0, "edgecolors": SURFACE}


def _legend_handles(top: Sequence[FrozenTrial], with_unstable: bool) -> list[Any]:
    from matplotlib.lines import Line2D

    h = [Line2D([], [], ls="", marker="o", color=SERIES[0], ms=6, label="COMPLETE"),
         Line2D([], [], ls="", marker="o", mfc="none", mec=MUTED, ms=6, label=STATE_LABELS["PRUNED"])]
    if with_unstable:
        h.append(Line2D([], [], ls="", marker="x", color=UNSTABLE_COLOR, ms=6, label=STATE_LABELS["UNSTABLE"]))
    for i, t in enumerate(top):
        h.append(Line2D([], [], ls="", marker="o", mfc="none", mec=TOP_COLORS[i], mew=1.8, ms=10,
                        label=f"{i + 1}. #{t.number} ({t.value:.4f})"))
    return h


def _fig_history(trials: Sequence[FrozenTrial], top: Sequence[FrozenTrial], title: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    shown = [t for t in trials if t.state in FINISHED_STATES and trial_value(t) is not None]
    for t in shown:
        ax.scatter([t.number], [trial_value(t)], zorder=3, **_state_style(t))
    # o ana kadarki en iyi COMPLETE değer (basamak)
    xs, ys, best = [], [], -math.inf
    for t in sorted(trials, key=lambda t: t.number):
        if t.state == TrialState.COMPLETE and t.value is not None and t.value > best:
            best = float(t.value)
        if best > -math.inf:
            xs.append(t.number)
            ys.append(best)
    if xs:
        ax.step(xs, ys, where="post", color=SERIES[1], lw=1.6, zorder=2, label="o ana kadarki en iyi")
    for i, t in enumerate(top):
        ax.scatter([t.number], [t.value], s=110, facecolors="none", edgecolors=TOP_COLORS[i], linewidths=1.8, zorder=4)
    from matplotlib.lines import Line2D

    handles = _legend_handles(top, any(_is_unstable(t) for t in trials))
    handles.insert(2, Line2D([], [], color=SERIES[1], lw=1.6, label="o ana kadarki en iyi"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    ax.set_xlabel("Deneme no")
    ax.set_ylabel("Hedef: en iyi doğrulama macro-F1")
    if trials:
        ax.set_xlim(-0.8, max(t.number for t in trials) + 0.8)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    return _save(fig, path)


def _fig_intermediate(trials: Sequence[FrozenTrial], top: Sequence[FrozenTrial], title: str, path: Path) -> Path:
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    top_ids = {t.number: i for i, t in enumerate(top)}
    max_ep = 1
    for t in trials:
        if not t.intermediate_values or t.number in top_ids:
            continue
        steps = sorted(t.intermediate_values)
        max_ep = max(max_ep, steps[-1])
        if t.state == TrialState.PRUNED:
            ax.plot(steps, [t.intermediate_values[s] for s in steps], color=MUTED, alpha=0.55, lw=0.9, zorder=1)
            ax.scatter([steps[-1]], [t.intermediate_values[steps[-1]]], marker="x" if _is_unstable(t) else "o",
                       s=14, color=UNSTABLE_COLOR if _is_unstable(t) else MUTED, zorder=2)
        else:
            ax.plot(steps, [t.intermediate_values[s] for s in steps], color=SERIES[0], alpha=0.45, lw=1.0, zorder=2)
    for t in top:
        steps = sorted(t.intermediate_values)
        if not steps:
            continue
        max_ep = max(max_ep, steps[-1])
        i = top_ids[t.number]
        ax.plot(steps, [t.intermediate_values[s] for s in steps], color=TOP_COLORS[i], lw=2.0, zorder=3)
    handles = [Line2D([], [], color=SERIES[0], alpha=0.6, lw=1.0, label="COMPLETE"),
               Line2D([], [], color=MUTED, lw=0.9, label="PRUNED (budandığı epoch'ta biter)")]
    handles += [Line2D([], [], color=TOP_COLORS[i], lw=2.0, label=f"{i + 1}. #{t.number} ({t.value:.4f})")
                for i, t in enumerate(top)]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Bildirilen değer (o ana kadarki en iyi val macro-F1)")
    ax.set_xlim(0.7, max_ep + 0.3)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    return _save(fig, path)


def _fig_params(cfg: Config, trials: Sequence[FrozenTrial], top: Sequence[FrozenTrial], title: str, path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharey=True)
    shown = [t for t in trials if t.state in FINISHED_STATES and trial_value(t) is not None]
    top_ids = {t.number: i for i, t in enumerate(top)}
    for ax, name in zip(axes.flat, SEARCH_PARAMS):
        r = cfg.optuna.search_space[name]
        for t in shown:
            if name in t.params:
                ax.scatter([t.params[name]], [trial_value(t)], zorder=3, **_state_style(t))
                if t.number in top_ids:
                    ax.scatter([t.params[name]], [t.value], s=110, facecolors="none",
                               edgecolors=TOP_COLORS[top_ids[t.number]], linewidths=1.8, zorder=4)
        if r.log:
            ax.set_xscale("log")
            ax.set_xlim(r.low / 1.4, r.high * 1.4)
        else:
            pad = 0.04 * (r.high - r.low)
            ax.set_xlim(r.low - pad, r.high + pad)
        ax.set_title(f"{PARAM_LABELS[name]}  [{r.low:g}, {r.high:g}]{' log' if r.log else ''}", loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("Hedef (en iyi val macro-F1)")
    fig.legend(handles=_legend_handles(top, any(_is_unstable(t) for t in trials)), loc="upper left",
               ncol=3 + len(top), bbox_to_anchor=(0.01, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.suptitle(title, x=0.01, y=0.995, ha="left")
    return _save(fig, path)


def _fig_importance(importance: dict[str, Any], title: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    vals = importance.get("values")
    n = importance.get("n_trials_used", 0)
    if vals:
        names = list(vals)[::-1]  # en önemli üstte
        x = [vals[k] for k in names]
        ys = np.arange(len(names))
        ax.barh(ys, x, color=SERIES[0], height=0.6)
        for y, v in zip(ys, x):
            ax.annotate(f"{v:.2f}", (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                        color=INK)
        ax.set_yticks(ys, [PARAM_LABELS.get(k, k) for k in names])
        ax.set_xlim(0, max(1.0, max(x) * 1.15))
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("fANOVA önemi (toplam 1)")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, f"Önem hesaplanamadı: {importance.get('reason')}", ha="center", va="center", color=INK_2,
                transform=ax.transAxes)
    ax.set_title(f"{title}\nfANOVA (seed {IMPORTANCE_SEED}) · {n} COMPLETE denemeyle yaklaşık",
                 loc="left")
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Rapor
# ---------------------------------------------------------------------------


def write_optuna_report(study: optuna.Study, cfg: Config, out_dir: Path, *, storage_file: Path | None = None,
                        log=None) -> dict[str, Any]:
    """trials.csv, study_summary.json ve 08-11 grafiklerini out_dir altına yazar; özeti döndürür."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trials = sorted(study.get_trials(deepcopy=False), key=lambda t: t.number)
    k = cfg.optuna.final_top_k
    top = top_complete(trials, k)
    counts = {s.name: sum(1 for t in trials if t.state == s) for s in TrialState}
    finished = counts["COMPLETE"] + counts["PRUNED"]
    budget = cfg.optuna.n_trials
    partial = finished < budget
    unstable = sum(1 for t in trials if _is_unstable(t))
    importance = compute_importance(study)

    startup = list(study.user_attrs.get("startup_params") or [])
    startup_runs: list[dict[str, Any]] = []
    for i, conf in enumerate(startup):
        ran = [t.number for t in trials if t.params == conf and t.state in FINISHED_STATES]
        startup_runs.append({"index": i, "params": conf, "finished_trial_numbers": ran})

    durations = [d for d in (_duration_s(t) for t in trials) if d is not None]
    starts = [t.datetime_start for t in trials if t.datetime_start]
    ends = [t.datetime_complete for t in trials if t.datetime_complete]
    env = environment_summary()
    best = top[0] if top else None
    summary: dict[str, Any] = {
        "schema": STUDY_SUMMARY_SCHEMA,
        "partial": partial,
        "partial_note": (f"Arama bitmedi: {finished}/{budget} deneme sayıldı (COMPLETE + PRUNED). Rapor kısmidir."
                         if partial else None),
        "study_name": study.study_name,
        "expected_study_name": study_name(cfg),
        "storage_file": str(storage_file) if storage_file else None,
        "model_key": cfg.model.key,
        "timm_id": cfg.model.timm_id,
        "common_config_hash": cfg.common_config_hash,
        "search_settings_hash": cfg.search_settings_hash,
        "study_user_attrs": {k2: study.user_attrs.get(k2) for k2 in
                             ("model_key", "timm_id", "common_config_hash", "search_settings_hash", "created_at")},
        "versions": {"study": study.user_attrs.get("versions"),
                     "report": {"optuna": optuna.__version__, "timm": env["timm"], "torch": env["torch"]}},
        "settings": cfg.to_resolved_dict()["optuna"],
        "final_epochs": cfg.train.epochs,
        "counts": {**counts, "unstable": unstable, "finished": finished, "budget": budget},
        "best_trial": _trial_record(best) if best else None,
        "top_complete": [{"rank": i + 1, **_trial_record(t)} for i, t in enumerate(top)],
        "top_k": k,
        "startup": startup_runs,
        "sampler_seeds": study.user_attrs.get("sampler_seeds"),
        "importance": importance,
        "total_trial_seconds": round(sum(durations), 1),
        "wall_seconds": round((max(ends) - min(starts)).total_seconds(), 1) if starts and ends else None,
        "files": {},
        "written_at": now_iso(),
    }

    csv_path = write_trials_csv(out_dir / TRIALS_CSV_FILENAME, trials)
    tag = " · KISMİ" if partial else ""
    title = (f"{cfg.model.key} ({cfg.model.timm_id}) · {finished}/{budget} deneme · COMPLETE {counts['COMPLETE']}, "
             f"PRUNED {counts['PRUNED']}, FAIL {counts['FAIL']}{tag}")
    figures: list[Path] = []
    with plt.rc_context(_STYLE):
        figures.append(_fig_history(trials, top, f"Optuna geçmişi · {title}", out_dir / FIG_HISTORY))
        figures.append(_fig_intermediate(trials, top, f"Epoch başına bildirilen değerler · {title}",
                                         out_dir / FIG_INTERMEDIATE))
        figures.append(_fig_params(cfg, trials, top, f"Parametre - hedef · {title}", out_dir / FIG_PARAMS))
        figures.append(_fig_importance(importance, f"Parametre önemi · {title}", out_dir / FIG_IMPORTANCE))
    summary["files"] = {"trials_csv": str(csv_path), "figures": [str(p) for p in figures]}
    write_json(out_dir / STUDY_SUMMARY_FILENAME, _clean(summary))
    if log is not None:
        log.info("Optuna raporu%s: %d deneme (COMPLETE %d, PRUNED %d, FAIL %d, kararsız %d) -> %s",
                 " (KISMİ)" if partial else "", len(trials), counts["COMPLETE"], counts["PRUNED"], counts["FAIL"],
                 unstable, out_dir)
        for i, t in enumerate(top):
            log.info("  %d. #%d  değer %.4f  best_epoch %s  %s", i + 1, t.number, t.value,
                     t.user_attrs.get("best_epoch"), format_params(t.params))
    return summary


# ---------------------------------------------------------------------------
# Son eğitim (scripts/tune.py --step final)
# ---------------------------------------------------------------------------

FINAL_DIRNAME = "final"
FINAL_SELECTION_FILENAME = "final_selection.json"
FINAL_SELECTION_SCHEMA = "kvasir_optuna_final_selection/v1"
FIG_FINAL = "12_son_egitim_top3.png"
SELECTION_RULE = ("tam bütçede (train.epochs) en yüksek doğrulama macro-F1 (best.pt); eşitlikte daha yüksek arama "
                  "değeri; o da eşitse küçük deneme no. Test setine bakılmaz.")


def final_root(cfg: Config, arm: str) -> Path:
    """outputs/fold<id>/<kol>/final/"""
    return cfg.output.output_root / f"fold{cfg.data.fold_id}" / arm / FINAL_DIRNAME


def final_run_dir(cfg: Config, arm: str, rank: int, trial_number: int) -> Path:
    """outputs/fold<id>/<kol>/final/rank<k>_trial<NNN>/"""
    return final_root(cfg, arm) / f"rank{rank}_trial{trial_number:03d}"


def final_selection_path(cfg: Config) -> Path:
    """outputs/fold<id>/final_selection.json"""
    return cfg.output.output_root / f"fold{cfg.data.fold_id}" / FINAL_SELECTION_FILENAME


def select_final(candidates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """SELECTION_RULE: tam bütçe doğrulama macro-F1 (azalan), arama değeri (azalan), deneme no (artan)."""
    if not candidates:
        raise ValueError("seçilecek aday yok")
    return min(candidates, key=lambda c: (-float(c["full_val_macro_f1"]), -float(c["search_value"]), int(c["trial"])))


def first_best_epoch(history: Sequence[dict[str, Any]], key: str = "val_macro_f1") -> int | None:
    """train_log.csv'de en yüksek değerin ilk görüldüğü epoch (engine'deki '>' karşılaştırmasıyla aynı kural)."""
    best_v, best_e = None, None
    for h in history:
        v = h.get(key)
        if v is not None and (best_v is None or v > best_v):
            best_v, best_e = v, int(h["epoch"])
    return best_e


def write_final_figure(candidates: Sequence[dict[str, Any]], selected_trial: int, title: str, path: Path) -> Path:
    """Sol: adayların epoch başına doğrulama macro-F1'i (seçilen kalın). Sağ: arama değeri - tam bütçe değeri."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [3, 2]})
        handles = []
        for c in candidates:
            color = TOP_COLORS[(c["rank"] - 1) % len(TOP_COLORS)]
            sel = c["trial"] == selected_trial
            hist = read_train_log(Path(c["run_dir"]) / "train_log.csv")
            ep = [h["epoch"] for h in hist]
            vals = [h.get("val_macro_f1") for h in hist]
            ax1.plot(ep, vals, color=color, lw=2.2 if sel else 1.1, alpha=1.0 if sel else 0.6, zorder=3 if sel else 2)
            be = c.get("best_epoch")
            if be in ep:
                ax1.scatter([be], [vals[ep.index(be)]], s=46 if sel else 26, color=color, edgecolor=SURFACE,
                            linewidth=1.2, zorder=4)
            handles.append(Line2D([], [], color=color, lw=2.2 if sel else 1.1,
                                  label=f"{c['rank']}. #{c['trial']}{'  (seçilen)' if sel else ''}"))
        handles.append(Line2D([], [], ls="", marker="o", color=INK_2, ms=5, label="best.pt epoch'u"))
        ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Doğrulama macro-F1")
        ax1.set_title("Tam bütçe eğitim eğrileri", loc="left")
        ax1.legend(handles=handles, loc="lower right")

        ys = np.arange(len(candidates))[::-1]
        for y, c in zip(ys, candidates):
            color = TOP_COLORS[(c["rank"] - 1) % len(TOP_COLORS)]
            sel = c["trial"] == selected_trial
            a, b = float(c["search_value"]), float(c["full_val_macro_f1"])
            ax2.plot([a, b], [y, y], color=MUTED, lw=1.2, zorder=1)
            ax2.scatter([a], [y], s=48, facecolors="none", edgecolors=color, linewidths=1.6, zorder=3)
            ax2.scatter([b], [y], s=70 if sel else 48, color=color, edgecolor=INK if sel else SURFACE,
                        linewidth=1.4, zorder=3)
            ax2.annotate(f"{b:.4f}", (b, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8,
                         color=INK, fontweight="bold" if sel else "normal")
        allv = [float(c[k]) for c in candidates for k in ("search_value", "full_val_macro_f1")]
        lo, hi = min(allv), max(allv)
        pad = max(0.01, 0.15 * (hi - lo))
        ax2.set_xlim(max(-0.02, lo - pad), min(1.02, hi + pad))
        ax2.set_ylim(-0.7, len(candidates) - 0.3)
        ax2.set_yticks(ys, [f"{c['rank']}. #{c['trial']}{' *' if c['trial'] == selected_trial else ''}"
                            for c in candidates])
        ax2.grid(axis="y", visible=False)
        ax2.set_xlabel("Doğrulama macro-F1")
        ax2.set_title("Arama değeri → tam bütçe değeri", loc="left")
        ax2.legend(handles=[Line2D([], [], ls="", marker="o", mfc="none", mec=INK_2, ms=6, label="arama (en iyi epoch)"),
                            Line2D([], [], ls="", marker="o", color=INK_2, ms=6, label="tam bütçe (best.pt)")],
                   loc="upper left", bbox_to_anchor=(0.0, -0.16), ncol=2)
        fig.suptitle(title, x=0.01, ha="left")
        fig.tight_layout()
        return _save(fig, path)


# ---------------------------------------------------------------------------
# <model_key>_optuna.json (scripts/test.py)
# ---------------------------------------------------------------------------

OPTUNA_RESULTS_SCHEMA = "kvasir_optuna_results/v1"
OPTUNA_RESULTS_SUFFIX = "_optuna.json"


def optuna_results_filename(model_key: str) -> str:
    return f"{model_key}{OPTUNA_RESULTS_SUFFIX}"


def optuna_stage_label(cfg: Config) -> str:
    """ör. 'optuna (TPE, 30 deneme × 15 epoch, en iyi 3 → 100 epoch)'; değerler config'den."""
    o = cfg.optuna
    return (f"optuna ({o.sampler.name.upper()}, {o.n_trials} deneme × {o.trial_epochs} epoch, "
            f"en iyi {o.final_top_k} → {cfg.train.epochs} epoch)")


def build_optuna_section(cfg: Config, study: optuna.Study, selection: dict[str, Any]) -> dict[str, Any]:
    """Payload'daki 'optuna' bölümü: ayarlar, sayılar, süreler, en iyi deneme, ilk k, seçilen ve bütün denemeler."""
    trials = sorted(study.get_trials(deepcopy=False), key=lambda t: t.number)
    durations = [d for d in (_duration_s(t) for t in trials) if d is not None]
    best = top_complete(trials, 1)
    sel = selection["selected"]
    return {
        "study_name": study.study_name,
        "settings": cfg.to_resolved_dict()["optuna"],
        "versions": study.user_attrs.get("versions"),
        "counts": {
            "complete": sum(1 for t in trials if t.state == TrialState.COMPLETE),
            "pruned": sum(1 for t in trials if t.state == TrialState.PRUNED),
            "fail": sum(1 for t in trials if t.state == TrialState.FAIL),
            "unstable": sum(1 for t in trials if _is_unstable(t)),
        },
        "search_seconds": round(sum(durations), 1),
        "final_seconds": round(sum(float(c["seconds"]) for c in selection["candidates"]), 1),
        "best_trial": ({"number": best[0].number, "value": float(best[0].value),
                        "params": {k: best[0].params[k] for k in SEARCH_PARAMS}} if best else None),
        "top_k": [{"rank": c["rank"], "trial": c["trial"], "params": c["params"], "search_value": c["search_value"],
                   "full_val_macro_f1": c["full_val_macro_f1"], "best_epoch": c["best_epoch"]}
                  for c in selection["candidates"]],
        "selected": {"trial": sel["trial"], "params": sel["params"], "rule": selection["rule"]},
        "trials": [{"number": t.number, "state": t.state.name,
                    "value": float(t.value) if t.value is not None else None,
                    "params": {k: t.params[k] for k in SEARCH_PARAMS if k in t.params},
                    "best_epoch": t.user_attrs.get("best_epoch"), "seconds": t.user_attrs.get("seconds"),
                    "intermediate": [float(t.intermediate_values[s]) for s in sorted(t.intermediate_values)]}
                   for t in trials],
    }


def build_optuna_payload(base: dict[str, Any], *, cfg: Config, hyperparameters: dict[str, Any],
                         optuna_section: dict[str, Any]) -> dict[str, Any]:
    """report.build_no_optuna_payload çıktısını aynı anahtar sırasıyla optuna sürümüne çevirir.

    Farklar: schema, stage, hyperparameters (seçilen değerlerle çözümlenmiş train bloğu), common_config_hash'ten
    sonra search_settings_hash, arms'tan önce optuna bölümü. Diğer bütün alanlar (arms dahil) aynen kalır.
    """
    out: dict[str, Any] = {}
    for key, value in base.items():
        if key == "arms":
            out["optuna"] = optuna_section
        if key == "schema":
            value = OPTUNA_RESULTS_SCHEMA
        elif key == "stage":
            value = optuna_stage_label(cfg)
        elif key == "hyperparameters":
            value = hyperparameters
        out[key] = value
        if key == "common_config_hash":
            out["search_settings_hash"] = cfg.search_settings_hash
    return out
