"""
Generate text samples from model checkpoints to track training progress.

This is one of the most intuitive ways to understand what your model has learned:
watch it go from random gibberish → repetitive patterns → coherent text.

Usage:
    # Generate from latest checkpoint
    uv run python scripts/generate_samples.py --checkpoint out/pretrain/smollm-1b/final

    # Generate from specific checkpoint with custom prompts
    uv run python scripts/generate_samples.py \
        --checkpoint out/pretrain/smollm-1b/step-00002000 \
        --prompts "The meaning of life is" "def fibonacci(n):" "Once upon a time"

    # Compare multiple checkpoints side by side
    uv run python scripts/generate_samples.py \
        --checkpoint out/pretrain/smollm-1b/step-00001000 \
                     out/pretrain/smollm-1b/step-00003000 \
                     out/pretrain/smollm-1b/final
"""

import argparse
import sys
from pathlib import Path

import torch
from rich.console import Console
from rich.panel import Panel

console = Console()

DEFAULT_PROMPTS = [
    "The capital of France is",
    "In a recent study, scientists discovered that",
    "def quicksort(arr):",
    "The theory of relativity states that",
    "Once upon a time in a small village,",
    "The most important thing about machine learning is",
]


def load_model(checkpoint_path: str):
    """Load a LitGPT model from checkpoint."""
    from litgpt import LLM

    console.print(f"[blue]Loading model from {checkpoint_path}...[/blue]")
    llm = LLM.load(checkpoint_path)
    console.print("[green]  Model loaded successfully[/green]")
    return llm


def generate_text(
    llm,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
) -> str:
    """Generate text from a prompt."""
    return llm.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )


def run_generation(
    checkpoint_paths: list[str],
    prompts: list[str],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
):
    """Generate samples from one or more checkpoints."""
    for ckpt_path in checkpoint_paths:
        ckpt_name = Path(ckpt_path).name

        console.print(f"\n[bold]{'=' * 60}[/bold]")
        console.print(f"[bold]  Checkpoint: {ckpt_name}[/bold]")
        console.print(f"[bold]{'=' * 60}[/bold]")

        try:
            llm = load_model(ckpt_path)
        except Exception as e:
            console.print(f"[red]Failed to load checkpoint: {e}[/red]")
            continue

        for i, prompt in enumerate(prompts):
            console.print(f"\n[bold cyan]Prompt {i+1}:[/bold cyan] {prompt}")

            try:
                output = generate_text(
                    llm, prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                )
                # Show generated part highlighted
                generated = output[len(prompt):]
                console.print(Panel(
                    f"[bold]{prompt}[/bold][green]{generated}[/green]",
                    title=f"Generation (temp={temperature}, top_k={top_k})",
                    border_style="dim",
                ))
            except Exception as e:
                console.print(f"[red]  Generation failed: {e}[/red]")

        # Free GPU memory between checkpoints
        del llm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Generate text samples from checkpoints")
    parser.add_argument(
        "--checkpoint",
        type=str,
        nargs="+",
        required=True,
        help="Path(s) to checkpoint directory",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="+",
        default=None,
        help="Custom prompts (default: use built-in set)",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=200,
        help="Maximum tokens to generate per prompt",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (0 = greedy, 1 = more random)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=50,
        help="Top-k sampling (limits vocabulary per step)",
    )
    args = parser.parse_args()

    prompts = args.prompts or DEFAULT_PROMPTS

    console.print("[bold]=" * 50)
    console.print("[bold]  Text Generation from Checkpoints")
    console.print("[bold]=" * 50)
    console.print(f"  Checkpoints: {len(args.checkpoint)}")
    console.print(f"  Prompts: {len(prompts)}")
    console.print(f"  Max tokens: {args.max_new_tokens}")
    console.print(f"  Temperature: {args.temperature}")

    run_generation(
        args.checkpoint,
        prompts,
        args.max_new_tokens,
        args.temperature,
        args.top_k,
    )


if __name__ == "__main__":
    main()
