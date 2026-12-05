r"""Run the model end to end: build it, inspect it, and overfit a copy task.

This is the first executable entry point in the project. Milestones M0-M3 are
complete, so there is a model that can do a forward and backward pass, but the real
training stack is not here yet:

    M4  label-smoothing loss, Noam learning-rate schedule
    M5  BPE tokenizer, Multi30k dataset, token-based batching
    M6  the training loop proper: AMP, gradient accumulation, checkpoint/resume

So this script deliberately uses plain ``F.cross_entropy`` and plain Adam at a fixed
learning rate. Those are NOT the paper's choices -- the paper uses label smoothing
eps=0.1 (sec. 5.4) and the Noam schedule with 4000 warmup steps (sec. 5.3) -- and
they are not a deviation either, because this is a smoke demo rather than a training
run. M4 replaces both. Nothing here is imported by the library.

What the copy task proves
-------------------------
The task is to echo the source sequence: target[i] == source[i]. It is trivial, which
is exactly why it is useful as a first integration check. Driving the loss to near
zero requires that the whole chain works:

    - cross-attention actually reaches the encoder memory (otherwise the decoder has
      no access to the source and cannot do better than the unigram prior),
    - the causal mask does not leak (a leak makes this task trivially solvable by
      reading the answer, which is why the script also checks for leakage directly),
    - the embedding scale, positional encoding and residual stream are wired such
      that gradients flow to every parameter.

A model that cannot overfit 64 short sequences has a bug, and this script is the
cheapest place to find it. Run:

    .venv/Scripts/python.exe scripts/demo.py
    .venv/Scripts/python.exe scripts/demo.py --config configs/multi30k_small.yaml
    .venv/Scripts/python.exe scripts/demo.py --steps 600 --batch-size 32
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812  (the conventional alias)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from transformer.model import Transformer  # noqa: E402
from transformer.utils import load_config, resolve_device, seed_everything  # noqa: E402

PAD_ID = 0
BOS_ID = 1
FIRST_CONTENT_ID = 2  # ids 0 and 1 are reserved for pad and bos


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the Transformer, report its size, and overfit a copy task.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "tiny_debug.yaml",
        help="config file to build the model from",
    )
    parser.add_argument("--steps", type=int, default=600, help="optimiser steps")
    parser.add_argument("--batch-size", type=int, default=16, help="sequences per step")
    parser.add_argument("--seq-len", type=int, default=8, help="content tokens per sequence")
    parser.add_argument("--dataset-size", type=int, default=64, help="distinct sequences")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--device", default="auto", help="'auto', 'cpu' or 'cuda'; auto prefers cuda"
    )
    parser.add_argument(
        "--skip-training", action="store_true", help="only build and inspect the model"
    )
    return parser.parse_args()


def heading(text: str) -> None:
    print(f"\n{text}")
    print("-" * len(text))


def report_model(model: Transformer, config_name: str) -> None:
    """Print the parameter accounting, against the paper where it applies."""
    heading(f"Model: {config_name}")
    print(
        f"  d_model={model.d_model}  n_heads={model.n_heads}  "
        f"encoder={len(model.encoder.layers)}  decoder={len(model.decoder.layers)}"
    )
    print(f"  vocab={model.vocab_size}  norm={model.norm_position}  tied={model.share_embeddings}")

    total = model.count_parameters()
    print(f"\n  parameters: {total:,}")
    for component, count in model.parameter_breakdown().items():
        if count:
            print(f"    {component:<20} {count:>12,}  ({100 * count / total:4.1f}%)")

    # Only the base config is the paper's model, so only it gets compared.
    if model.vocab_size == 37000 and model.d_model == 512 and len(model.encoder.layers) == 6:
        published = 65_000_000
        print(
            f"\n  paper reports ~{published:,} for base; this is {total:,} "
            f"({100 * total / published:.1f}%). The ~3% residual is unexplained and "
            "logged as finding F1 in docs/deviations.md."
        )


def check_causality(model: Transformer, device: torch.device) -> None:
    """Confirm the assembled model cannot see the future, before training on it.

    Worth doing here as well as in the test suite: if this fails, the loss curve
    below is meaningless, because a leaking decoder can solve the copy task by
    reading the answer out of its own input.
    """
    heading("Causality check")
    model.eval()
    src = torch.randint(FIRST_CONTENT_ID, model.vocab_size, (4, 9), device=device)
    tgt = torch.randint(FIRST_CONTENT_ID, model.vocab_size, (4, 7), device=device)

    with torch.no_grad():
        baseline = model(src, tgt)
        perturbed = tgt.clone()
        perturbed[:, 3:] = (perturbed[:, 3:] + 5) % (model.vocab_size - 2) + FIRST_CONTENT_ID
        after = model(src, perturbed)

    leaked = not torch.equal(baseline[:, :3], after[:, :3])
    drift = (baseline[:, :3] - after[:, :3]).abs().max().item()
    status = "LEAK" if leaked else "ok"
    print(f"  rewriting target positions 3: changed earlier logits by {drift:.3e}  [{status}]")
    if leaked:
        raise SystemExit("causality is broken; refusing to report a training curve")


def make_copy_dataset(
    dataset_size: int, seq_len: int, vocab_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a fixed copy-task dataset.

    Returns ``(src, tgt_input, tgt_output)`` where ``tgt_input`` is the target shifted
    right by one and prefixed with BOS -- the teacher-forcing shift that M5's batching
    code will own. Doing it here, explicitly, is also a demonstration of the model's
    contract: it does no shifting of its own.
    """
    src = torch.randint(FIRST_CONTENT_ID, vocab_size, (dataset_size, seq_len), device=device)
    tgt_output = src.clone()
    bos = torch.full((dataset_size, 1), BOS_ID, device=device)
    tgt_input = torch.cat([bos, src[:, :-1]], dim=1)
    return src, tgt_input, tgt_output


def train(model: Transformer, args: argparse.Namespace, device: torch.device) -> bool:
    """Overfit the copy dataset and print the loss curve.

    Returns True if the run looks healthy -- either converged, or still clearly
    descending. False only when the loss barely moved, which on a copy task means a
    wiring fault rather than a hyperparameter choice.
    """
    src, tgt_input, tgt_output = make_copy_dataset(
        args.dataset_size, args.seq_len, model.vocab_size, device
    )

    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    uniform_loss = torch.log(torch.tensor(float(model.vocab_size))).item()

    heading(f"Overfitting a copy task ({args.dataset_size} sequences of {args.seq_len} tokens)")
    print(f"  plain cross-entropy + Adam(lr={args.lr}); label smoothing and Noam arrive in M4")
    print(f"  loss at uniform random would be ln({model.vocab_size}) = {uniform_loss:.3f}\n")
    print(f"  {'step':>6}  {'loss':>8}  {'token acc':>9}")

    model.train()
    started = time.perf_counter()
    losses: list[float] = []

    for step in range(1, args.steps + 1):
        batch = torch.randint(0, args.dataset_size, (args.batch_size,), device=device)
        logits = model(src[batch], tgt_input[batch])
        loss = F.cross_entropy(
            logits.reshape(-1, model.vocab_size),
            tgt_output[batch].reshape(-1),
            ignore_index=PAD_ID,
        )

        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        # Not in the paper; a plain safety rail so a bad step cannot wreck the demo.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()

        losses.append(loss.item())
        if step == 1 or step % max(1, args.steps // 10) == 0:
            with torch.no_grad():
                accuracy = (logits.argmax(-1) == tgt_output[batch]).float().mean().item()
            print(f"  {step:>6}  {loss.item():>8.4f}  {accuracy:>8.1%}")

    elapsed = time.perf_counter() - started

    model.eval()
    with torch.no_grad():
        logits = model(src, tgt_input)
        accuracy = (logits.argmax(-1) == tgt_output).float().mean().item()
        final_loss = F.cross_entropy(
            logits.reshape(-1, model.vocab_size), tgt_output.reshape(-1)
        ).item()

    print(f"\n  {args.steps} steps in {elapsed:.1f}s ({elapsed / args.steps * 1000:.0f} ms/step)")
    print(f"  full-dataset loss {final_loss:.4f} (from {uniform_loss:.3f} at uniform random)")
    print(f"  full-dataset token accuracy {accuracy:.1%}")

    # Three outcomes, not two. A larger vocabulary needs many more steps to reach
    # high accuracy while still learning perfectly well -- multi30k_small has a
    # 10000-token vocabulary against tiny_debug's 64, so ln(V) starts at 9.2 instead
    # of 4.2 and the same step budget lands much further from convergence. Reporting
    # that as a wiring fault would be wrong, and alarming.
    #
    # The threshold is meaningful on THIS task specifically: the source tokens are
    # drawn uniformly, so the unigram distribution is itself uniform and there is no
    # unigram shortcut to ln(V). Any substantial drop below it therefore means the
    # decoder is genuinely conditioning on the source -- which is exactly the wiring
    # claim being made. A broken model sits at ln(V) and cannot clear this bar.
    learned_a_lot = final_loss < 0.75 * uniform_loss

    if accuracy > 0.95:
        print("\n  The model learned the task. The forward and backward paths are wired.")
    elif learned_a_lot:
        print(
            f"\n  Learning, but not converged: loss fell from {uniform_loss:.2f} to "
            f"{final_loss:.2f}. Nothing here suggests a wiring fault -- a bigger "
            "vocabulary needs a bigger step budget. Try --steps 4000."
        )
    else:
        print(
            f"\n  Loss barely moved ({uniform_loss:.2f} -> {final_loss:.2f}). On a copy "
            "task that points at the wiring rather than the hyperparameters: suspect "
            "cross-attention not reaching the encoder memory, or the mask plumbing."
        )
    return accuracy > 0.95 or learned_a_lot


def main() -> int:
    args = parse_args()

    config = load_config(args.config)
    seed_everything(args.seed, deterministic=config.deterministic)
    device = resolve_device(args.device)

    model = Transformer.from_config(config, pad_id=PAD_ID).to(device)
    report_model(model, args.config.name)
    print(f"\n  device: {device}")

    if args.seq_len + 1 > config.model.max_seq_len:
        raise SystemExit(
            f"--seq-len {args.seq_len} needs max_seq_len >= {args.seq_len + 1}, but "
            f"{args.config.name} sets {config.model.max_seq_len}"
        )

    check_causality(model, device)

    if args.skip_training:
        print("\n--skip-training given; stopping after inspection.")
        return 0

    return 0 if train(model, args, device) else 1


if __name__ == "__main__":
    raise SystemExit(main())
