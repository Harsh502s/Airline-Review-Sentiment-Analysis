"""Fine-tune one encoder for sentiment + six aspect ratings, export ONNX int8, report metrics.

Self-contained: needs only reviews.parquet (and, optionally, baseline_predictions.parquet for a
paired comparison). On a Colab GPU runtime:

    !pip install -q "transformers>=4.48" onnx onnxruntime sentencepiece
    !python train_transformer.py --data reviews.parquet --baseline baseline_predictions.parquet

Other encoders: --model answerdotai/ModernBERT-base (English) or --model xlm-roberta-base.
Outputs go to --out (point it at Drive to survive a disconnect): the best checkpoint,
model.onnx, model.int8.onnx, the tokenizer, predictions.parquet and report.json.
Re-running the same command resumes from the last finished epoch.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ASPECTS = ["seat_comfort", "cabin_staff", "food", "entertainment", "ground_service", "value"]
SEED = 42


class MultiTask(nn.Module):
    """Shared encoder, a sentiment head and a six-output aspect head."""

    def __init__(self, name: str):
        super().__init__()
        # eager attention exports to ONNX reliably
        self.encoder = AutoModel.from_pretrained(name, attn_implementation="eager").float()
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.sentiment = nn.Linear(hidden, 2)
        self.aspects = nn.Linear(hidden, len(ASPECTS))

    def forward(self, input_ids, attention_mask):
        """Return (sentiment logits, aspect ratings on the 1-5 scale, unclipped)."""
        h = self.drop(self.encoder(input_ids=input_ids, attention_mask=attention_mask)[0][:, 0])
        return self.sentiment(h), 3 + 2 * self.aspects(h)


def model_text(df: pd.DataFrame) -> pd.Series:
    """Title and body as one string (same input as the baselines)."""
    return (df["title"].fillna("") + "\n" + df["text"]).str.strip()


def loader(df, tok, batch, max_len, shuffle=False):
    """Dynamic-padding batches of (ids, mask, label or -100, aspects with NaN for missing)."""
    rows = list(zip(model_text(df),
                    df["label"].astype("Float64").fillna(-100).astype(int),
                    df[ASPECTS].astype("float32").to_numpy()))

    def collate(items):
        texts, labels, aspects = zip(*items)
        enc = tok(list(texts), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        return (enc["input_ids"], enc["attention_mask"], torch.tensor(labels),
                torch.from_numpy(np.stack(aspects)))

    return DataLoader(rows, batch_size=batch, shuffle=shuffle, collate_fn=collate, num_workers=0)


def loss_fn(logits, pred_aspects, labels, aspects, aspect_weight=0.5):
    """Cross-entropy plus masked MSE; missing labels and ratings contribute nothing."""
    cls = nn.functional.cross_entropy(logits, labels, ignore_index=-100, reduction="sum")
    cls = cls / (labels != -100).sum().clamp(min=1)
    mask = ~torch.isnan(aspects)
    mse = ((pred_aspects - torch.nan_to_num(aspects)) ** 2 * mask).sum() / mask.sum().clamp(min=1)
    return cls + aspect_weight * mse / 4  # / 4 puts squared 1-5 errors near the scale of the CE


def predict(run, batches):
    """`run(ids, mask)` over all batches; returns (sentiment logits, aspects) as arrays."""
    logits, aspects = zip(*(run(ids, mask) for ids, mask, *_ in batches))
    return np.concatenate(logits), np.clip(np.concatenate(aspects), 1, 5)


def positive_prob(logits, temperature=1.0):
    """Softmax probability of the positive class."""
    return torch.softmax(torch.from_numpy(logits).float() / temperature, 1)[:, 1].numpy()


def fit_temperature(logits, labels):
    """One scalar fitted on val, the usual post-hoc calibration."""
    x, y = torch.from_numpy(logits).float(), torch.from_numpy(labels).long()
    grid = np.exp(np.linspace(np.log(0.25), np.log(8), 200))
    return float(min(grid, key=lambda t: nn.functional.cross_entropy(x / t, y).item()))


# --- metrics: identical definitions to airline_reviews.models ---

def metrics(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    out = {"n": int(len(y)), "positive_rate": float(y.mean()),
           "macro_f1": float(f1_score(y, p >= 0.5, average="macro", labels=[0, 1], zero_division=0)),
           "accuracy": float(((p >= 0.5) == y).mean()),
           "brier": float(brier_score_loss(y, p, pos_label=1))}
    if 0 < y.sum() < len(y):
        out["pr_auc_positive"] = float(average_precision_score(y, p))
        out["pr_auc_negative"] = float(average_precision_score(1 - y, 1 - p))
    return out


def reliability(y, p, bins=10):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            conf, acc = float(p[mask].mean()), float(y[mask].mean())
            ece += mask.mean() * abs(conf - acc)
            table.append({"bin": b, "n": int(mask.sum()), "mean_predicted": conf, "observed": acc})
    return float(ece), table


def bootstrap(y, p, p_base=None, n_boot=1000, seed=SEED):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    keys = ["macro_f1", "pr_auc_positive", "pr_auc_negative"]
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        m = metrics(y[i], p[i])
        base = metrics(y[i], np.asarray(p_base)[i]) if p_base is not None else {}
        for k in keys:
            if k in m:
                draws[k].append(m[k] - base.get(k, 0.0))
    return {k: [float(v) for v in np.percentile(d, [2.5, 97.5])] for k, d in draws.items() if d}


def evaluate(df, p, aspects, train_means, baseline=None):
    """Report for one set of predictions over `df` (val, test and external rows)."""
    full = df.assign(p=p, year=df["review_date"].dt.year,
                     english=df["language"].eq("en").map({True: "en", False: "non-en"}))
    out = {}
    for split, g in full.groupby("split"):
        lab = g[g["label"].notna()]
        y = lab["label"].astype(int).to_numpy()
        res = metrics(y, lab["p"])
        if split != "val":
            res["ci95"] = bootstrap(y, lab["p"])
            res["ece"], res["reliability"] = reliability(y, lab["p"])
            res["slices"] = {
                col: sorted(({col: str(k), **metrics(s["label"], s["p"])}
                             for k, s in lab.groupby(lab[col].astype("string").fillna("unknown"))
                             if len(s) >= 100), key=lambda r: r["macro_f1"])
                for col in ("airline", "cabin", "year", "language", "english")}
            wrong = lab[(lab["p"] >= 0.5) != (lab["label"] == 1)]
            picks = pd.concat([wrong[wrong["label"] == 0].nlargest(15, "p"),
                               wrong[wrong["label"] == 1].nsmallest(15, "p")])
            res["errors"] = [{"review_id": r.review_id, "label": int(r.label),
                              "p_positive": float(r.p), "excerpt": r.text[:200]}
                             for r in picks.itertuples()]
            if baseline is not None:
                joined = lab[["review_id", "label", "p"]].merge(baseline, on="review_id",
                                                                suffixes=("", "_b"))
                if len(joined) != len(lab):
                    raise ValueError(f"baseline predictions cover {len(joined)} of {len(lab)} rows")
                res["minus_baseline_ci95"] = bootstrap(joined["label"].astype(int), joined["p"],
                                                       joined["p_base"])
        err = np.abs(aspects[(full["split"] == split).to_numpy()] - g[ASPECTS].to_numpy(float))
        if np.isfinite(err).any():
            truth = g[ASPECTS].to_numpy(float)
            res["aspects"] = {
                a: {"n": int(np.isfinite(err[:, i]).sum()), "mae": float(np.nanmean(err[:, i])),
                    "within_1": float((err[:, i][np.isfinite(err[:, i])] <= 1).mean()),
                    "mae_train_mean": float(np.nanmean(np.abs(truth[:, i] - train_means[a])))}
                for i, a in enumerate(ASPECTS) if np.isfinite(err[:, i]).any()}
        out[split] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="reviews.parquet")
    ap.add_argument("--baseline", help="baseline_predictions.parquet from the TF-IDF run")
    ap.add_argument("--baseline-column", default="logreg", choices=["logreg", "linear_svm"],
                    help="use the champion named in reports/sentiment_baselines.json")
    ap.add_argument("--model", default="distilbert-base-multilingual-cased")
    ap.add_argument("--out", default="transformer_out")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--limit", type=int, help="rows per split, for a smoke test only")
    args = ap.parse_args()

    from onnxruntime import InferenceSession
    from onnxruntime.quantization import QuantType, quantize_dynamic

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.data)
    if args.limit:
        df = df.groupby("split").sample(args.limit, random_state=SEED, replace=False)
    train = df[(df["split"] == "train") & (df["label"].notna() | df[ASPECTS].notna().any(axis=1))]
    held = df[df["split"].isin(["val", "test", "external"])].reset_index(drop=True)
    is_val = ((held["split"] == "val") & held["label"].notna()).to_numpy()
    val = held[is_val]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = MultiTask(args.model).to(device)

    def run_torch(ids, mask):
        with torch.no_grad():
            logits, aspects = model(ids.to(device), mask.to(device))
        return logits.float().cpu().numpy(), aspects.float().cpu().numpy()

    train_batches = loader(train, tok, args.batch, args.max_len, shuffle=True)
    val_batches = loader(val, tok, args.batch * 2, args.max_len)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(train_batches) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, total // 10, total)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    start, best, history = 0, -1.0, []
    last = out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start, best, history = state["epoch"] + 1, state["best"], state["history"]

    for epoch in range(start, args.epochs):
        model.train()
        running = 0.0
        for step, (ids, mask, labels, aspects) in enumerate(train_batches):
            with torch.autocast(device, enabled=device == "cuda"):
                logits, pred = model(ids.to(device), mask.to(device))
                loss = loss_fn(logits.float(), pred.float(), labels.to(device), aspects.to(device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{len(train_batches)} loss {running / (step + 1):.4f}")
        model.eval()
        logits, _ = predict(run_torch, val_batches)
        score = metrics(val["label"].astype(int), positive_prob(logits))["macro_f1"]
        history.append({"epoch": epoch, "train_loss": running / len(train_batches), "val_macro_f1": score})
        print(history[-1])
        if score > best:
            best = score
            torch.save(model.state_dict(), out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best": best, "history": history}, last)

    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    model.eval()
    tok.save_pretrained(out)

    held_batches = loader(held, tok, args.batch * 2, args.max_len)
    torch_logits, torch_aspects = predict(run_torch, held_batches)

    cpu = model.to("cpu")
    example = tok(["short text", "a somewhat longer example text"], padding=True, return_tensors="pt")
    dynamic = {0: "batch", 1: "sequence"}
    torch.onnx.export(
        cpu, (example["input_ids"], example["attention_mask"]), str(out / "model.onnx"),
        input_names=["input_ids", "attention_mask"], output_names=["logits", "aspects"],
        dynamic_axes={"input_ids": dynamic, "attention_mask": dynamic,
                      "logits": {0: "batch"}, "aspects": {0: "batch"}},
        opset_version=17, dynamo=False)
    quantize_dynamic(out / "model.onnx", out / "model.int8.onnx", weight_type=QuantType.QInt8)
    session = InferenceSession(str(out / "model.int8.onnx"), providers=["CPUExecutionProvider"])

    def run_onnx(ids, mask):
        return session.run(None, {"input_ids": ids.numpy(), "attention_mask": mask.numpy()})

    int8_logits, int8_aspects = predict(run_onnx, held_batches)

    baseline = None
    if args.baseline:
        baseline = pd.read_parquet(args.baseline)[["review_id", args.baseline_column]]
        baseline = baseline.rename(columns={args.baseline_column: "p_base"})
    means = train[ASPECTS].mean().to_dict()
    report = {"model": args.model, "args": vars(args), "history": history}
    preds = held[["review_id", "split", "label"]].copy()
    for name, logits, aspects in (("fp32", torch_logits, torch_aspects),
                                  ("onnx_int8", int8_logits, int8_aspects)):
        t = fit_temperature(logits[is_val], val["label"].astype(int).to_numpy())
        preds[name] = positive_prob(logits, t)
        report[name] = {"temperature": t,
                        "file_mb": (out / ("model.int8.onnx" if "int8" in name else "model.onnx"))
                        .stat().st_size / 1e6,
                        "splits": evaluate(held, preds[name].to_numpy(), aspects, means, baseline)}
    preds.to_parquet(out / "predictions.parquet", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    for name in ("fp32", "onnx_int8"):
        print(name, {s: round(v["macro_f1"], 4) for s, v in report[name]["splits"].items()})


if __name__ == "__main__":
    main()
