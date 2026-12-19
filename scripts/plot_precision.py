import argparse
import contextlib
import io
import json
from pathlib import Path

from minitron.config import TrainConfig, tiny_preset
from minitron.data import CharDataset
from train import train

OUT_JSON = Path("runs/precision_losses.json")
OUT_PNG = Path("runs/precision_losses.png")
PRECISIONS = ("fp32", "bf16", "bf16-pure")


def run_all() -> dict[str, list[float]]:
    ds = CharDataset(TrainConfig.data_path)
    mc, tc = tiny_preset(ds.vocab_size)
    curves = {}
    for precision in PRECISIONS:
        with contextlib.redirect_stdout(io.StringIO()):
            curves[precision], _ = train(mc, tc, ds, precision=precision)
        print(f"{precision:9s} | loss {curves[precision][0]:.4f} -> {curves[precision][-1]:.4f}")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(curves, f, indent=2)
    return curves


def plot(curves: dict[str, list[float]]) -> None:
    try:
        import matplotlib
    except ImportError:
        print(f"no matplotlib: curves are in {OUT_JSON}, replot with --from-json elsewhere")
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fp32 = curves["fp32"]
    fig, (ax_loss, ax_diff) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for i, (name, losses) in enumerate(curves.items()):
        color = f"C{i}"  # same color for a precision in both panels
        ax_loss.plot(losses, label=name, color=color)
        if name != "fp32":
            ax_diff.plot(
                [a - b for a, b in zip(losses, fp32)], label=f"{name} - fp32", color=color
            )
    ax_loss.set_ylabel("loss")
    ax_loss.legend()
    ax_diff.axhline(0.0, color="grey", linewidth=0.8)
    ax_diff.set_ylabel("Δloss vs fp32")
    ax_diff.set_xlabel("step")
    ax_diff.legend()
    fig.suptitle("tiny preset, DP=1: fp32 vs bf16 (+fp32 masters) vs bf16-pure")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    print(f"plot written to {OUT_PNG}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--from-json", action="store_true", help=f"replot {OUT_JSON}, no training")
    args = p.parse_args()
    if args.from_json:
        with open(OUT_JSON) as f:
            curves = json.load(f)
    else:
        curves = run_all()
    plot(curves)


if __name__ == "__main__":
    main()
