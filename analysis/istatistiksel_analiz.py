"""Dört deney koşulunun (A-D) test tahminleri üzerinden istatistiksel karşılaştırma.

Her koşul tek eğitimdir (tohum 0); bu yüzden belirsizlik test görüntüleri üzerinden ölçülür
(docs/makale_hazirlik_raporu.html, Bölüm 7):

  * Koşul başına macro-F1 / doğruluk için bootstrap %95 güven aralığı (10.000 tekrar)
  * İki koşul arasındaki fark için eşleştirilmiş bootstrap %95 GA (aynı yeniden örneklenmiş görüntüler)
  * McNemar kesin testi (uyumsuz çiftler üzerinde iki taraflı binom testi), Holm düzeltmesi
  * Sınıf bazında F1 farkları
  * Parlama miktarına (onarım maskesi oranı) göre üç dilimde doğruluk farkı

Test etiketleri ve tahminler experiments/<koşul>/<model>/results/<run_id>/predictions.csv
dosyalarından okunur; GPU veya model ağırlığı gerekmez.

Kullanım (depo kökünden):
    python analysis/istatistiksel_analiz.py
Çıktılar: analysis/sonuclar/*.csv, analysis/sonuclar/ozet.md, analysis/figures/*.png
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "analysis" / "sonuclar"
SEKIL = KOK / "analysis" / "figures"

N_BOOT = 10_000
TOHUM = 0

KOSULLAR = {
    "A": ("A_original_fixed", "İşlenmemiş veri · sabit HP"),
    "B": ("B_processed_fixed", "Parlaması giderilmiş · sabit HP"),
    "C": ("C_original_optuna", "İşlenmemiş veri · Optuna"),
    "D": ("D_processed_optuna", "Parlaması giderilmiş · Optuna"),
}
MODELLER = {
    "resnet18": "ResNet-18",
    "convnextv2_tiny": "ConvNeXt V2-Tiny",
    "deit3_small": "DeiT III-Small",
}
# (fark adı, sonraki, önceki, ne ölçer)
ANA_KARSILASTIRMALAR = [
    ("B − A", "B", "A", "Veri etkisi (sabit HP)"),
    ("D − C", "D", "C", "Veri etkisi (her kolda ayrı Optuna)"),
    ("C − A", "C", "A", "Optuna etkisi (işlenmemiş veri)"),
    ("D − B", "D", "B", "Optuna etkisi (parlaması giderilmiş veri)"),
]
MIMARI_CIFTLERI = [
    ("convnextv2_tiny", "resnet18"),
    ("deit3_small", "resnet18"),
    ("convnextv2_tiny", "deit3_small"),
]

# Grafik renkleri (dataviz referans paleti, açık yüzey)
YUZEY, MUREKKEP, IKINCIL, IZGARA, EKSEN = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERI_1, SERI_2 = "#257de0", "#f47230"  # 1: işlenmemiş, 2: parlaması giderilmiş
KIRMIZI, NOTR = "#ec4647", "#efefef"


# ---------------------------------------------------------------------------
# Veri yükleme
# ---------------------------------------------------------------------------
def tahminleri_oku(kosul: str, model: str):
    klasor = KOK / "experiments" / KOSULLAR[kosul][0] / model / "results" / f"{model}_fold0_original_seed0"
    with open(klasor / "predictions.csv", encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    anahtar = [s["rel_path"].rsplit(".", 1)[0] for s in satirlar]  # .jpg / .png farkını at
    y = np.array([int(s["true_label"]) for s in satirlar])
    p = np.array([int(s["pred_label"]) for s in satirlar])
    sinif_adlari = {}
    for s in satirlar:
        sinif_adlari[int(s["true_label"])] = s["true_class"]
    metrik = json.loads((klasor / "metrics.json").read_text(encoding="utf-8"))
    return anahtar, y, p, sinif_adlari, metrik


def parlama_oranlari() -> dict[str, float]:
    """Test görüntüsü başına onarım maskesi oranı (%) - data/islem_kaydi.csv."""
    oran = {}
    with open(KOK / "data" / "islem_kaydi.csv", encoding="utf-8-sig", newline="") as f:
        for s in csv.DictReader(f):
            yol = s["kaynak"].replace("\\", "/")
            if yol.startswith("test/"):
                oran[yol[len("test/"):].rsplit(".", 1)[0]] = float(s["onarim_maskesi_%"])
    return oran


# ---------------------------------------------------------------------------
# Metrikler
# ---------------------------------------------------------------------------
def macro_f1_karisiklik(k: np.ndarray) -> np.ndarray:
    """k: (..., K, K) karışıklık matrisi (satır gerçek). Macro-F1 döndürür (...)."""
    tp = np.diagonal(k, axis1=-2, axis2=-1)
    fp = k.sum(axis=-2) - tp
    fn = k.sum(axis=-1) - tp
    pay = 2 * tp
    payda = 2 * tp + fp + fn
    f1 = np.divide(pay, payda, out=np.zeros_like(pay, dtype=float), where=payda > 0)
    return f1.mean(axis=-1)


def sinif_f1(y, p, K):
    k = np.zeros((K, K))
    np.add.at(k, (y, p), 1)
    tp = np.diag(k)
    return 2 * tp / (2 * tp + (k.sum(0) - tp) + (k.sum(1) - tp))


def holm(pler):
    pler = np.asarray(pler, dtype=float)
    m = len(pler)
    sira = np.argsort(pler)
    duz = np.empty(m)
    en_buyuk = 0.0
    for i, j in enumerate(sira):
        en_buyuk = max(en_buyuk, (m - i) * pler[j])
        duz[j] = min(1.0, en_buyuk)
    return duz


def mcnemar(dogru_a, dogru_b):
    """b = yalnız A doğru (A doğru, B yanlış), c = yalnız B doğru; kesin iki taraflı p."""
    b = int(np.sum(dogru_a & ~dogru_b))
    c = int(np.sum(~dogru_a & dogru_b))
    p = 1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, p


def ga(dizi):
    lo, hi = np.percentile(dizi, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
def main() -> None:
    CIKTI.mkdir(parents=True, exist_ok=True)
    SEKIL.mkdir(parents=True, exist_ok=True)

    # --- tahminleri oku ve test görüntülerini hizala ---
    calismalar = {}
    ortak_anahtar = None
    for k in KOSULLAR:
        for m in MODELLER:
            anahtar, y, p, adlar, metrik = tahminleri_oku(k, m)
            sira = np.argsort(anahtar)
            anahtar = [anahtar[i] for i in sira]
            if ortak_anahtar is None:
                ortak_anahtar, y_ortak, sinif_adlari = anahtar, y[sira], adlar
            assert anahtar == ortak_anahtar, f"{k}/{m}: test görüntüleri farklı"
            assert np.array_equal(y[sira], y_ortak), f"{k}/{m}: etiketler farklı"
            calismalar[(k, m)] = dict(p=p[sira], metrik=metrik)
    y = y_ortak
    n = len(y)
    K = len(sinif_adlari)
    siniflar = [sinif_adlari[i] for i in range(K)]

    # --- ortak bootstrap ağırlıkları (bütün koşullar aynı yeniden örneklemeyi kullanır) ---
    rng = np.random.default_rng(TOHUM)
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=N_BOOT).astype(np.float32)  # (B, n)

    def boot_f1(p):
        kod = np.zeros((n, K * K), dtype=np.float32)
        kod[np.arange(n), y * K + p] = 1.0
        kar = (W @ kod).reshape(N_BOOT, K, K)
        return macro_f1_karisiklik(kar)

    def boot_acc(p):
        return (W @ (y == p).astype(np.float32)) / n

    boot = {}
    satirlar_kosul = []
    for (k, m), c in calismalar.items():
        p = c["p"]
        kar = np.zeros((K, K))
        np.add.at(kar, (y, p), 1)
        f1 = float(macro_f1_karisiklik(kar))
        acc = float(np.mean(y == p))
        mt = c["metrik"]
        assert abs(f1 - mt["macro_f1"]) < 1e-9 and abs(acc - mt["accuracy"]) < 1e-9, (k, m)
        bf, ba = boot_f1(p), boot_acc(p)
        boot[(k, m)] = (bf, ba)
        f_lo, f_hi = ga(bf)
        a_lo, a_hi = ga(ba)
        satirlar_kosul.append(dict(
            kosul=k, kosul_adi=KOSULLAR[k][1], model=m, model_adi=MODELLER[m],
            best_epoch=mt["best_epoch"], val_macro_f1=round(mt["val_macro_f1"], 4),
            test_macro_f1=round(f1, 4), f1_ga_alt=round(f_lo, 4), f1_ga_ust=round(f_hi, 4),
            test_accuracy=round(acc, 4), acc_ga_alt=round(a_lo, 4), acc_ga_ust=round(a_hi, 4),
            mcc=round(mt["mcc"], 4), macro_auc=round(mt["macro_auc_ovr"], 4),
            log_loss=round(mt["log_loss"], 4), brier=round(mt["brier"], 4), ece=round(mt["ece"], 4),
            hata_sayisi=int(np.sum(y != p)),
        ))

    # --- eşleştirilmiş karşılaştırmalar ---
    def karsilastir(k2, m2, k1, m1):
        p2, p1 = calismalar[(k2, m2)]["p"], calismalar[(k1, m1)]["p"]
        bf2, ba2 = boot[(k2, m2)]
        bf1, ba1 = boot[(k1, m1)]
        d_f1 = bf2 - bf1
        d_acc = ba2 - ba1
        b, c, pval = mcnemar(p2 == y, p1 == y)
        f2 = next(r["test_macro_f1"] for r in satirlar_kosul if r["kosul"] == k2 and r["model"] == m2)
        f1 = next(r["test_macro_f1"] for r in satirlar_kosul if r["kosul"] == k1 and r["model"] == m1)
        kar2 = np.zeros((K, K)); np.add.at(kar2, (y, p2), 1)
        kar1 = np.zeros((K, K)); np.add.at(kar1, (y, p1), 1)
        nokta = float(macro_f1_karisiklik(kar2) - macro_f1_karisiklik(kar1))
        lo, hi = ga(d_f1)
        alo, ahi = ga(d_acc)
        return dict(
            f1_sonraki=f2, f1_onceki=f1, delta_f1=round(nokta, 4),
            delta_ga_alt=round(lo, 4), delta_ga_ust=round(hi, 4),
            p_bootstrap_iki_tarafli=round(float(min(1.0, 2 * min(np.mean(d_f1 <= 0), np.mean(d_f1 >= 0)))), 4),
            delta_acc=round(float(np.mean(p2 == y) - np.mean(p1 == y)), 4),
            acc_ga_alt=round(alo, 4), acc_ga_ust=round(ahi, 4),
            yalniz_sonraki_dogru=b, yalniz_onceki_dogru=c, p_mcnemar=pval,
        )

    ana = []
    for ad, k2, k1, olcer in ANA_KARSILASTIRMALAR:
        for m in MODELLER:
            r = dict(karsilastirma=ad, olcer=olcer, model=m, model_adi=MODELLER[m])
            r.update(karsilastir(k2, m, k1, m))
            ana.append(r)
    for r, ph in zip(ana, holm([r["p_mcnemar"] for r in ana])):
        r["p_mcnemar"] = round(r["p_mcnemar"], 4)
        r["p_holm"] = round(float(ph), 4)

    mimari = []
    for k in KOSULLAR:
        for m2, m1 in MIMARI_CIFTLERI:
            r = dict(kosul=k, karsilastirma=f"{MODELLER[m2]} − {MODELLER[m1]}")
            r.update(karsilastir(k, m2, k, m1))
            mimari.append(r)
    for r, ph in zip(mimari, holm([r["p_mcnemar"] for r in mimari])):
        r["p_mcnemar"] = round(r["p_mcnemar"], 4)
        r["p_holm"] = round(float(ph), 4)

    # --- sınıf bazında F1 farkları (veri etkisi) ---
    sinif_satirlari = []
    for ad, k2, k1, _ in ANA_KARSILASTIRMALAR[:2]:
        for m in MODELLER:
            f2 = sinif_f1(y, calismalar[(k2, m)]["p"], K)
            f1 = sinif_f1(y, calismalar[(k1, m)]["p"], K)
            for i, s in enumerate(siniflar):
                sinif_satirlari.append(dict(karsilastirma=ad, model=m, model_adi=MODELLER[m], sinif=s,
                                            f1_onceki=round(f1[i], 4), f1_sonraki=round(f2[i], 4),
                                            delta_f1=round(f2[i] - f1[i], 4)))

    # --- parlama miktarına göre dilimler (onarım maskesi oranı, test setinde üçte birlik dilimler) ---
    oran_sozluk = parlama_oranlari()
    oran = np.array([oran_sozluk[a] for a in ortak_anahtar])
    sinirlar = np.quantile(oran, [1 / 3, 2 / 3])
    dilim = np.digitize(oran, sinirlar)  # 0 düşük, 1 orta, 2 yüksek
    dilim_adlari = ["düşük", "orta", "yüksek"]
    dilim_satirlari = []
    for ad, k2, k1, _ in ANA_KARSILASTIRMALAR[:2]:
        for m in MODELLER:
            d2 = calismalar[(k2, m)]["p"] == y
            d1 = calismalar[(k1, m)]["p"] == y
            for j in range(3):
                s = dilim == j
                Wj = W[:, s]
                fark = (Wj @ (d2[s].astype(np.float32) - d1[s].astype(np.float32))) / np.maximum(Wj.sum(1), 1)
                lo, hi = ga(fark)
                b, c, pval = mcnemar(d2[s], d1[s])
                dilim_satirlari.append(dict(
                    karsilastirma=ad, model=m, model_adi=MODELLER[m], dilim=dilim_adlari[j],
                    onarim_orani_aralik=f"{oran[s].min():.2f}–{oran[s].max():.2f}", n=int(s.sum()),
                    acc_onceki=round(float(d1[s].mean()), 4), acc_sonraki=round(float(d2[s].mean()), 4),
                    delta_acc=round(float(d2[s].mean() - d1[s].mean()), 4),
                    ga_alt=round(lo, 4), ga_ust=round(hi, 4), p_mcnemar=round(pval, 4)))

    # --- dosyalar ---
    def yaz(ad, satirlar):
        with open(CIKTI / ad, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(satirlar)

    yaz("kosul_metrikleri.csv", satirlar_kosul)
    yaz("ana_karsilastirmalar.csv", ana)
    yaz("mimari_karsilastirmalari.csv", mimari)
    yaz("sinif_f1_farklari.csv", sinif_satirlari)
    yaz("parlama_dilimleri.csv", dilim_satirlari)
    ozet_yaz(satirlar_kosul, ana, mimari, dilim_satirlari, sinirlar, n)

    # --- şekiller ---
    stil()
    sekil_kosullar(satirlar_kosul)
    sekil_farklar(ana)
    sekil_sinif_isi(sinif_satirlari, siniflar)
    print(f"Tamam: {len(calismalar)} çalışma, n={n} test görüntüsü, {N_BOOT} bootstrap -> {CIKTI.relative_to(KOK)}")


# ---------------------------------------------------------------------------
def ozet_yaz(kosul, ana, mimari, dilim, sinirlar, n):
    yuzde = lambda v: f"{100 * v:.2f}"  # noqa: E731
    pp = lambda v: f"{100 * v:+.2f}"  # noqa: E731
    sat = [f"# İstatistiksel analiz özeti (otomatik üretildi)\n",
           f"n = {n} test görüntüsü · {N_BOOT} bootstrap tekrarı (tohum {TOHUM}) · %95 yüzdelik güven aralıkları\n",
           "## Koşul başına test sonuçları\n",
           "| Model | Koşul | Test macro-F1 (%95 GA) | Doğruluk | MCC | Macro AUC | ECE | Hata |",
           "|---|---|---|---|---|---|---|---|"]
    for r in kosul:
        sat.append(f"| {r['model_adi']} | {r['kosul']} | {yuzde(r['test_macro_f1'])} "
                   f"({yuzde(r['f1_ga_alt'])}–{yuzde(r['f1_ga_ust'])}) | {yuzde(r['test_accuracy'])} | "
                   f"{r['mcc']:.4f} | {r['macro_auc']:.4f} | {r['ece']:.4f} | {r['hata_sayisi']} |")
    sat += ["\n## Ana karşılaştırmalar (Δ macro-F1, yüzde puan)\n",
            "| Karşılaştırma | Model | Δ macro-F1 | %95 GA | Yalnız sonraki doğru / yalnız önceki doğru | McNemar p | Holm p |",
            "|---|---|---|---|---|---|---|"]
    for r in ana:
        sat.append(f"| {r['karsilastirma']} ({r['olcer']}) | {r['model_adi']} | {pp(r['delta_f1'])} | "
                   f"[{pp(r['delta_ga_alt'])}, {pp(r['delta_ga_ust'])}] | {r['yalniz_sonraki_dogru']} / "
                   f"{r['yalniz_onceki_dogru']} | {r['p_mcnemar']:.3f} | {r['p_holm']:.3f} |")
    sat += ["\n## Mimari karşılaştırmaları (aynı koşulda, Δ macro-F1)\n",
            "| Koşul | Karşılaştırma | Δ macro-F1 | %95 GA | McNemar p | Holm p |", "|---|---|---|---|---|---|"]
    for r in mimari:
        sat.append(f"| {r['kosul']} | {r['karsilastirma']} | {pp(r['delta_f1'])} | "
                   f"[{pp(r['delta_ga_alt'])}, {pp(r['delta_ga_ust'])}] | {r['p_mcnemar']:.3f} | {r['p_holm']:.3f} |")
    sat += [f"\n## Parlama miktarına göre doğruluk farkı (onarım maskesi oranı sınırları: "
            f"{sinirlar[0]:.2f}% ve {sinirlar[1]:.2f}%)\n",
            "| Karşılaştırma | Model | Dilim | n | Doğruluk önce → sonra | Δ | %95 GA | McNemar p |",
            "|---|---|---|---|---|---|---|---|"]
    for r in dilim:
        sat.append(f"| {r['karsilastirma']} | {r['model_adi']} | {r['dilim']} | {r['n']} | "
                   f"{yuzde(r['acc_onceki'])} → {yuzde(r['acc_sonraki'])} | {pp(r['delta_acc'])} | "
                   f"[{pp(r['ga_alt'])}, {pp(r['ga_ust'])}] | {r['p_mcnemar']:.3f} |")
    (CIKTI / "ozet.md").write_text("\n".join(sat) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
def stil():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
        "figure.facecolor": YUZEY, "axes.facecolor": YUZEY, "savefig.facecolor": YUZEY,
        "axes.edgecolor": EKSEN, "axes.labelcolor": IKINCIL, "text.color": MUREKKEP,
        "xtick.color": IKINCIL, "ytick.color": MUREKKEP, "axes.grid": True, "grid.color": IZGARA,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.axisbelow": True, "ytick.left": False,
    })


def sekil_kosullar(kosul):
    fig, eksenler = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True, sharey=True)
    sira = ["A", "B", "C", "D"]
    etiket = {"A": "A · İşlenmemiş, sabit HP", "B": "B · Giderilmiş, sabit HP",
              "C": "C · İşlenmemiş, Optuna", "D": "D · Giderilmiş, Optuna"}
    for ax, m in zip(eksenler, MODELLER):
        for i, k in enumerate(sira):
            r = next(x for x in kosul if x["model"] == m and x["kosul"] == k)
            renk = SERI_1 if k in ("A", "C") else SERI_2
            yy = len(sira) - 1 - i
            ax.plot([100 * r["f1_ga_alt"], 100 * r["f1_ga_ust"]], [yy, yy], color=renk, lw=2,
                    solid_capstyle="round")
            ax.plot(100 * r["test_macro_f1"], yy, "o", ms=8, color=renk, mec=YUZEY, mew=2)
        ax.set_title(MODELLER[m], loc="left", fontsize=11, color=MUREKKEP, fontweight="semibold")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Test macro-F1 (%)")
    eksenler[0].set_yticks(range(4))
    eksenler[0].set_yticklabels([etiket[k] for k in reversed(sira)])
    eksenler[0].set_ylim(-0.6, 3.6)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=SERI_1, marker="o", lw=2, ms=7, label="İşlenmemiş veri"),
                        Line2D([], [], color=SERI_2, marker="o", lw=2, ms=7, label="Parlaması giderilmiş veri")],
               loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.995, 0.985))
    fig.suptitle("Test macro-F1 ve %95 bootstrap güven aralığı", x=0.01, ha="left", y=0.97,
                 fontsize=12, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(SEKIL / "01_test_macro_f1_ga.png", dpi=160)
    plt.close(fig)


def sekil_farklar(ana):
    fig, eksenler = plt.subplots(1, 4, figsize=(13, 3.0), sharex=True, sharey=True)
    modeller = list(MODELLER)
    for ax, (ad, _, _, olcer) in zip(eksenler, ANA_KARSILASTIRMALAR):
        ax.axvline(0, color=EKSEN, lw=1.2, zorder=1)
        for i, m in enumerate(modeller):
            r = next(x for x in ana if x["karsilastirma"] == ad and x["model"] == m)
            yy = len(modeller) - 1 - i
            ax.plot([100 * r["delta_ga_alt"], 100 * r["delta_ga_ust"]], [yy, yy], color=SERI_1, lw=2,
                    solid_capstyle="round", zorder=2)
            ax.plot(100 * r["delta_f1"], yy, "o", ms=8, color=SERI_1, mec=YUZEY, mew=2, zorder=3)
        ax.set_title(f"{ad}\n{olcer}", loc="left", fontsize=10, color=MUREKKEP)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Δ macro-F1 (yüzde puan)")
    eksenler[0].set_yticks(range(3))
    eksenler[0].set_yticklabels([MODELLER[m] for m in reversed(modeller)])
    eksenler[0].set_ylim(-0.6, 2.6)
    fig.suptitle("Eşleştirilmiş farklar ve %95 bootstrap güven aralığı (0 = fark yok)", x=0.01, ha="left",
                 fontsize=12, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(SEKIL / "02_eslestirilmis_farklar.png", dpi=160)
    plt.close(fig)


def sekil_sinif_isi(sinif_satirlari, siniflar):
    sutunlar = [(ad, m) for ad, *_ in ANA_KARSILASTIRMALAR[:2] for m in MODELLER]
    M = np.array([[next(r["delta_f1"] for r in sinif_satirlari
                        if r["karsilastirma"] == ad and r["model"] == m and r["sinif"] == s)
                   for ad, m in sutunlar] for s in siniflar]) * 100
    sinir = max(abs(M.min()), abs(M.max()))
    cmap = LinearSegmentedColormap.from_list("ayrisan", [KIRMIZI, NOTR, SERI_1])
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.imshow(M, cmap=cmap, vmin=-sinir, vmax=sinir, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=9,
                    color=YUZEY if abs(v) > 0.6 * sinir else MUREKKEP)
    ax.set_xticks(range(len(sutunlar)))
    ax.set_xticklabels([f"{MODELLER[m]}\n{ad}" for ad, m in sutunlar], fontsize=9)
    ax.set_yticks(range(len(siniflar)))
    ax.set_yticklabels(siniflar)
    ax.tick_params(axis="x", colors=MUREKKEP, bottom=False)
    ax.grid(False)
    for k in ax.spines.values():
        k.set_visible(False)
    ax.axvline(2.5, color=YUZEY, lw=4)
    ax.set_title("Sınıf bazında F1 farkı, parlaması giderilmiş − işlenmemiş (yüzde puan; mavi = giderme lehine)",
                 loc="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(SEKIL / "03_sinif_f1_farklari.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
