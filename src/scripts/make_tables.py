"""
results/*.csv dosyalarından makale tablolarını ve grafiklerini üretir.  (Sahibi: K5)

Okuduğu formatlar:
  - src/evaluate.py çıktısı (model, train_data, seed, set, attack, eer_pct, auc, ...)
  - eski eval_ssl.py çıktısı / ozet_hepsi.csv (ckpt, set, n, eer_pct, auc, ...):
    model, train_data ve seed checkpoint adından çıkarılır (<model>_<clean|aug>_seed<N>.pt)
ΔEER her zaman yeniden hesaplanır: EER(deg_koşul) - EER(deg_clean), aynı checkpoint için.
Aynı (model, train_data, seed, set, attack) birden fazla dosyada varsa sonuncusu kalır (uyarı verilir).

Kullanım:
    python scripts/make_tables.py                          # results/*.csv -> results/tables, results/figures
    python scripts/make_tables.py --inputs results/ozet_hepsi.csv --lang en

Çıktılar:
    tables/table1_main.{csv,tex}        eval + itw EER (ve AUC), seed ortalaması ± std
    tables/table2_robustness.{csv,tex}  8 koşulda EER, ΔEER
    tables/table3_attacks.{csv,tex}     A07..A19 saldırı bazında EER (evaluate.py çıktısı varsa)
    tables/all_long.csv                 birleştirilmiş, temizlenmiş uzun tablo
    figures/fig1_robustness.png         koşul × EER; sol: temiz eğitim, sağ: aug eğitim
    figures/fig2_aug_gain.png           her koşulda EER(temiz) - EER(aug); pozitif = aug kazandırıyor
    figures/fig3_attacks.png            saldırı bazında EER (evaluate.py çıktısı varsa)
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["cnn", "cnn_cmn", "wav2vec2", "hubert", "wavlm", "ast"]
CONDS = ["clean", "mp3_16", "mp3_32", "opus_12", "gsm", "g711", "noise_20", "noise_10", "noise_5"]
ATTACKS = [f"A{i:02d}" for i in range(7, 20)]
LABELS = {
    "tr": {"model": {"cnn": "CNN (ResNet18)", "cnn_cmn": "CNN + CMN", "wav2vec2": "Wav2Vec 2.0", "hubert": "HuBERT", "wavlm": "WavLM",
                     "ast": "AST"},
           "train": {"clean": "Temiz", "aug": "Aug"},
           "cond": {"clean": "Temiz", "mp3_16": "MP3 16k", "mp3_32": "MP3 32k", "opus_12": "Opus 12k",
                    "gsm": "GSM", "g711": "G.711", "noise_20": "Gürültü 20dB", "noise_10": "Gürültü 10dB",
                    "noise_5": "Gürültü 5dB"},
           "eer": "EER (%)", "gain": "EER(temiz eğitim) − EER(aug eğitim), puan",
           "panel": {"clean": "Temiz veriyle eğitim", "aug": "Augmentation ile eğitim"},
           "cond_axis": "Test koşulu", "attack_axis": "Saldırı (ASVspoof 2019 LA eval)",
           "gain_note": "↑ aug daha iyi", "model_col": "Model", "train_col": "Eğitim"},
    "en": {"model": {"cnn": "CNN (ResNet18)", "cnn_cmn": "CNN + CMN", "wav2vec2": "Wav2Vec 2.0", "hubert": "HuBERT", "wavlm": "WavLM",
                     "ast": "AST"},
           "train": {"clean": "Clean", "aug": "Aug"},
           "cond": {"clean": "Clean", "mp3_16": "MP3 16k", "mp3_32": "MP3 32k", "opus_12": "Opus 12k",
                    "gsm": "GSM", "g711": "G.711", "noise_20": "Noise 20dB", "noise_10": "Noise 10dB",
                    "noise_5": "Noise 5dB"},
           "eer": "EER (%)", "gain": "EER(clean training) − EER(aug training), pp",
           "panel": {"clean": "Trained on clean data", "aug": "Trained with augmentation"},
           "cond_axis": "Test condition", "attack_axis": "Attack (ASVspoof 2019 LA eval)",
           "gain_note": "↑ aug better", "model_col": "Model", "train_col": "Training"},
}
# Kategorik renkler sabit sırayla (model kimliğine bağlı, sıraya değil); işaretçi ikinci kodlama
COLORS = {"cnn": "#257de0", "cnn_cmn": "#ee7fac", "wav2vec2": "#f47230", "hubert": "#00b894", "wavlm": "#f2a600",
          "ast": "#6a4ce2"}
MARKERS = {"cnn": "o", "cnn_cmn": "P", "wav2vec2": "s", "hubert": "^", "wavlm": "D", "ast": "v"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------- #
# Okuma ve normalize etme
# --------------------------------------------------------------------------- #
_CKPT_RE = re.compile(r"(?P<model>[a-z0-9_]+?)_(?P<train>clean|aug)_seed(?P<seed>\d+)")


def normalize(df: pd.DataFrame, source: str = "") -> pd.DataFrame:
    df = df.copy()
    if "train_data" not in df.columns:
        if "kurulum" in df.columns:
            df["train_data"] = df["kurulum"]
        parsed = df["ckpt"].astype(str).str.extract(_CKPT_RE) if "ckpt" in df.columns else None
        if parsed is None or parsed.isna().any().any():
            raise ValueError(f"{source}: model/train_data/seed çıkarılamadı (ckpt adı <model>_<clean|aug>_seed<N>.pt olmalı)")
        df["model"] = df.get("model", parsed["model"]).fillna(parsed["model"])
        df["train_data"] = df.get("train_data", parsed["train"]).fillna(parsed["train"])
        df["seed"] = parsed["seed"].astype(int)
    if "attack" not in df.columns:
        df["attack"] = "all"
    df["seed"] = df["seed"].astype(int)
    keep = ["model", "train_data", "seed", "set", "attack", "n", "eer_pct", "auc"] + \
           [c for c in ("f1_macro",) if c in df.columns]
    return df[keep]


def load_results(paths: list[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        frames.append(normalize(pd.read_csv(p), p).assign(_src=Path(p).name))
    if not frames:
        raise SystemExit("Hiç sonuç dosyası bulunamadı")
    df = pd.concat(frames, ignore_index=True)
    key = ["model", "train_data", "seed", "set", "attack"]
    dup = df.duplicated(key, keep="last")
    if dup.any():
        print(f"UYARI: {dup.sum()} tekrar eden satır (aynı model/eğitim/seed/set/saldırı); sonuncusu tutuldu:")
        print("  ", sorted(df.loc[df.duplicated(key, keep=False), "_src"].unique()))
    df = df[~dup].drop(columns="_src")
    # ΔEER: aynı checkpoint ve saldırı için deg_clean'e göre (eval/itw için tanımsız)
    ref = df[df["set"] == "deg_clean"].set_index(["model", "train_data", "seed", "attack"])["eer_pct"]
    m = df["set"].str.startswith("deg_")
    idx = pd.MultiIndex.from_frame(df.loc[m, ["model", "train_data", "seed", "attack"]])
    df["delta_eer"] = np.nan
    df.loc[m, "delta_eer"] = df.loc[m, "eer_pct"].values - ref.reindex(idx).values
    df["condition"] = np.where(m, df["set"].str[4:], "clean")
    return df


def _order(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_m"] = df["model"].map({m: i for i, m in enumerate(MODELS)}).fillna(99)
    df["_t"] = df["train_data"].map({"clean": 0, "aug": 1})
    return df.sort_values(["_m", "_t"]).drop(columns=["_m", "_t"])


def _pm(mean, std, nseed, digits=2):
    if pd.isna(mean):
        return "–"
    return f"{mean:.{digits}f}" if nseed < 2 or pd.isna(std) else f"{mean:.{digits}f} ± {std:.{digits}f}"


# --------------------------------------------------------------------------- #
# Tablolar
# --------------------------------------------------------------------------- #
def agg(df, by, val="eer_pct"):
    g = df.groupby(by, sort=False)[val]
    return g.mean().rename("mean").to_frame().join(g.std().rename("std")).join(g.count().rename("n_seed")).reset_index()


def table_main(df, L):
    d = df[(df["attack"] == "all") & df["set"].isin(["eval", "itw"])]
    rows = []
    for (m, t), g in _order(d).groupby(["model", "train_data"], sort=False):
        r = {L["model_col"]: L["model"].get(m, m), L["train_col"]: L["train"][t]}
        for s in ["eval", "itw"]:
            gs = g[g["set"] == s]
            r[f"{s} EER (%)"] = _pm(gs["eer_pct"].mean(), gs["eer_pct"].std(), len(gs))
            r[f"{s} AUC"] = _pm(gs["auc"].mean(), gs["auc"].std(), len(gs), 4)
        rows.append(r)
    return pd.DataFrame(rows)


def table_robust(df, L):
    d = df[(df["attack"] == "all") & df["set"].str.startswith("deg_")]
    conds = [c for c in CONDS if c in set(d["condition"])]
    rows = []
    for (m, t), g in _order(d).groupby(["model", "train_data"], sort=False):
        r = {L["model_col"]: L["model"].get(m, m), L["train_col"]: L["train"][t]}
        for c in conds:
            gc = g[g["condition"] == c]
            r[L["cond"][c]] = _pm(gc["eer_pct"].mean(), gc["eer_pct"].std(), len(gc))
        deg = g[g["condition"] != "clean"]
        r["ort. ΔEER" if L is LABELS["tr"] else "mean ΔEER"] = f"{deg['delta_eer'].mean():+.2f}"
        r["maks. ΔEER" if L is LABELS["tr"] else "max ΔEER"] = \
            f"{deg.groupby('condition')['delta_eer'].mean().max():+.2f}" if len(deg) else "–"
        rows.append(r)
    return pd.DataFrame(rows)


def table_attacks(df, L):
    d = df[(df["set"] == "eval") & df["attack"].isin(ATTACKS)]
    if d.empty:
        return None
    a = agg(d, ["model", "train_data", "attack"])
    a = _order(a)
    a["col"] = a["model"].map(lambda m: L["model"].get(m, m)) + " / " + a["train_data"].map(L["train"])
    t = a.pivot_table(index="attack", columns="col", values="mean", sort=False).reindex(ATTACKS).round(2)
    t = t[list(dict.fromkeys(a["col"]))]
    return t.reset_index().rename(columns={"attack": "Attack" if L is LABELS["en"] else "Saldırı"})


def write_table(t: pd.DataFrame, out: Path, caption: str):
    """CSV + IEEE'ye uygun LaTeX (booktabs). Geniş tablolar (>5 kolon) iki sütuna yayılır (table*)."""
    t.to_csv(out.with_suffix(".csv"), index=False)
    body = t.to_latex(index=False, escape=True, na_rep="--",
                      column_format="l" * 2 + "c" * (t.shape[1] - 2))
    for a, b in [("±", r"$\pm$"), ("Δ", r"$\Delta$"), ("−", "-"), ("–", "--")]:
        body = body.replace(a, b)
    wide = t.shape[1] > 5
    env = "table*" if wide else "table"
    width = r"\textwidth" if wide else r"\columnwidth"
    tex = (f"\\begin{{{env}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{tab:{out.stem}}}\n"
           f"\\resizebox{{{width}}}{{!}}{{%\n{body}}}\n\\end{{{env}}}\n")
    out.with_suffix(".tex").write_text(tex, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Grafikler
# --------------------------------------------------------------------------- #
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_robustness(df, L, out):
    import matplotlib.pyplot as plt
    d = df[(df["attack"] == "all") & df["set"].str.startswith("deg_")]
    a = agg(d, ["model", "train_data", "condition"])
    conds = [c for c in CONDS if c in set(a["condition"])]
    models = [m for m in MODELS if m in set(a["model"])]
    trains = [t for t in ("clean", "aug") if t in set(a["train_data"])]
    fig, axes = plt.subplots(1, len(trains), figsize=(5.2 * len(trains), 3.6), sharey=True, squeeze=False)
    x = np.arange(len(conds))
    for ax, t in zip(axes[0], trains):
        for m in models:
            g = a[(a["model"] == m) & (a["train_data"] == t)].set_index("condition").reindex(conds)
            ax.plot(x, g["mean"], color=COLORS.get(m, TEXT2), marker=MARKERS.get(m, "o"), lw=2, ms=6,
                    mec="white", mew=1.2, label=L["model"].get(m, m))
            if g["n_seed"].max() > 1:
                ax.fill_between(x, g["mean"] - g["std"], g["mean"] + g["std"], color=COLORS.get(m, TEXT2),
                                alpha=0.15, lw=0)
        ax.set_title(L["panel"][t], fontsize=10, color=TEXT, loc="left")
        ax.set_xticks(x, [L["cond"][c] for c in conds], rotation=35, ha="right")
        ax.set_xlabel(L["cond_axis"], fontsize=9, color=TEXT2)
        _style(ax)
    axes[0][0].set_ylabel(L["eer"], fontsize=9, color=TEXT2)
    axes[0][0].set_ylim(bottom=0)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(models), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_aug_gain(df, L, out):
    import matplotlib.pyplot as plt
    d = df[(df["attack"] == "all") & df["set"].str.startswith("deg_")]
    a = agg(d, ["model", "train_data", "condition"]).pivot_table(
        index=["model", "condition"], columns="train_data", values="mean")
    if not {"clean", "aug"} <= set(a.columns):
        return False
    gain = (a["clean"] - a["aug"]).rename("gain").reset_index()
    conds = [c for c in CONDS if c in set(gain["condition"])]
    models = [m for m in MODELS if m in set(gain["model"])]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(conds))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        g = gain[gain["model"] == m].set_index("condition").reindex(conds)["gain"]
        ax.bar(x - 0.4 + w * (i + 0.5), g, width=w * 0.9, color=COLORS.get(m, TEXT2),
               edgecolor="white", linewidth=1, label=L["model"].get(m, m))
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(x, [L["cond"][c] for c in conds], rotation=35, ha="right")
    ax.set_ylabel(L["gain"], fontsize=9, color=TEXT2)
    ax.text(0.005, 0.98, L["gain_note"], transform=ax.transAxes, fontsize=8, color=TEXT2, va="top")
    _style(ax)
    ax.legend(frameon=False, fontsize=9, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return True


def fig_attacks(df, L, out):
    import matplotlib.pyplot as plt
    d = df[(df["set"] == "eval") & df["attack"].isin(ATTACKS) & (df["train_data"] == "clean")]
    if d.empty:
        return False
    a = agg(d, ["model", "attack"])
    models = [m for m in MODELS if m in set(a["model"])]
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    x = np.arange(len(ATTACKS))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        g = a[a["model"] == m].set_index("attack").reindex(ATTACKS)["mean"]
        ax.bar(x - 0.4 + w * (i + 0.5), g, width=w * 0.9, color=COLORS.get(m, TEXT2),
               edgecolor="white", linewidth=1, label=L["model"].get(m, m))
    ax.set_xticks(x, ATTACKS)
    ax.set_xlabel(L["attack_axis"], fontsize=9, color=TEXT2)
    ax.set_ylabel(L["eer"], fontsize=9, color=TEXT2)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sonuç CSV'lerinden tablo ve grafik üretir")
    ap.add_argument("--inputs", nargs="+", default=None, help="varsayılan: results/*.csv")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--lang", choices=["tr", "en"], default="tr")
    a = ap.parse_args(argv)

    out = Path(a.out_dir)
    paths = a.inputs or [p for p in sorted(glob.glob(str(out / "*.csv")))]
    df = load_results(paths)
    L = LABELS[a.lang]
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "tables" / "all_long.csv", index=False, float_format="%.6g")

    tr = a.lang == "tr"
    t1 = table_main(df, L)
    write_table(t1, out / "tables" / "table1_main",
                "ASVspoof 2019 LA eval ve In-the-Wild EER (\\%), seed ortalaması $\\pm$ std" if tr else
                "EER (\\%) on ASVspoof 2019 LA eval and In-the-Wild, mean $\\pm$ std over seeds")
    t2 = table_robust(df, L)
    write_table(t2, out / "tables" / "table2_robustness",
                "Bozulma koşullarında EER (\\%) ve $\\Delta$EER (10k eval alt kümesi)" if tr else
                "EER (\\%) under degradations and $\\Delta$EER (10k eval subset)")
    t3 = table_attacks(df, L)
    if t3 is not None:
        write_table(t3, out / "tables" / "table3_attacks",
                    "Saldırı bazında EER (\\%), seed ortalaması" if tr else "Per-attack EER (\\%), mean over seeds")

    fig_robustness(df, L, out / "figures" / "fig1_robustness.png")
    fig_aug_gain(df, L, out / "figures" / "fig2_aug_gain.png")
    fig_attacks(df, L, out / "figures" / "fig3_attacks.png")

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(t1.to_string(index=False), "\n")
        print(t2.to_string(index=False), "\n")
        if t3 is not None:
            print(t3.to_string(index=False))
    print("Yazıldı:", out / "tables", out / "figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
