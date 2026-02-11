"""
Evaluate a trained LLM checkpoint using lm-eval-harness.

Runs standard benchmarks to assess model quality:
- HellaSwag: Common sense reasoning (expected: 42-48% for 1B @ 4B tokens)
- ARC-Easy: Science questions (expected: 50-58%)
- PIQA: Physical intuition (expected: 68-73%)
- WinoGrande: Pronoun resolution (expected: 52-56%)

Usage:
    # Evaluate latest checkpoint
    uv run python scripts/evaluate.py --checkpoint out/pretrain/smollm-1b/final

    # Evaluate specific checkpoint
    uv run python scripts/evaluate.py --checkpoint out/pretrain/smollm-1b/step-00004000

    # Quick eval (HellaSwag only)
    uv run python scripts/evaluate.py --checkpoint out/pretrain/smollm-1b/final --quick

    # Compare against baselines
    uv run python scripts/evaluate.py --checkpoint out/pretrain/smollm-1b/final --compare
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()

# Benchmarks to run
FULL_BENCHMARKS = [
    "hellaswag",
    "arc_easy",
    "piqa",
    "winogrande",
]

QUICK_BENCHMARKS = ["hellaswag"]

# Expected baselines for comparison
BASELINES = {
    "Random": {
        "hellaswag": 25.0,
        "arc_easy": 25.0,
        "piqa": 50.0,
        "winogrande": 50.0,
    },
    "GPT-2 124M": {
        "hellaswag": 31.6,
        "arc_easy": 43.7,
        "piqa": 62.9,
        "winogrande": 51.3,
    },
    "SmolLM 360M": {
        "hellaswag": 38.0,
        "arc_easy": 52.0,
        "piqa": 70.0,
        "winogrande": 52.5,
    },
    "SmolLM 1.7B": {
        "hellaswag": 52.0,
        "arc_easy": 63.0,
        "piqa": 75.0,
        "winogrande": 58.0,
    },
}


def convert_checkpoint_if_needed(checkpoint_path: str) -> str:
    """Convert LitGPT checkpoint to HuggingFace format if needed."""
    ckpt_path = Path(checkpoint_path)
    hf_path = ckpt_path.parent / f"{ckpt_path.name}_hf"

    # Check if already converted
    if (hf_path / "config.json").exists():
        console.print(f"[dim]  Using existing HF checkpoint: {hf_path}[/dim]")
        return str(hf_path)

    # Check if it's already a HF checkpoint
    if (ckpt_path / "config.json").exists():
        return str(ckpt_path)

    console.print(f"[blue]Converting checkpoint to HuggingFace format...[/blue]")
    try:
        subprocess.run(
            [sys.executable, "-m", "litgpt", "convert_to_huggingface",
             str(ckpt_path), "--output_dir", str(hf_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        console.print(f"[green]  Converted to: {hf_path}[/green]")
        return str(hf_path)
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Conversion failed: {e.stderr}[/red]")
        console.print("[yellow]Trying to evaluate LitGPT checkpoint directly...[/yellow]")
        return str(ckpt_path)


def run_evaluation(model_path: str, benchmarks: list[str], batch_size: int = 8) -> dict:
    """Run lm-eval-harness on the model."""
    tasks_str = ",".join(benchmarks)

    console.print(f"\n[bold blue]Running benchmarks: {tasks_str}[/bold blue]")
    console.print(f"  Model: {model_path}")
    console.print(f"  Batch size: {batch_size}")
    console.print("  This may take 10-30 minutes per benchmark...\n")

    output_dir = Path("out/eval")
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={model_path},dtype=bfloat16",
        "--tasks", tasks_str,
        "--batch_size", str(batch_size),
        "--output_path", str(output_dir),
        "--log_samples",
    ]

    console.print(f"[dim]Command: {' '.join(cmd)}[/dim]\n")

    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )
        console.print(result.stdout)

        # Parse results from output directory
        results = parse_eval_results(output_dir)
        return results

    except subprocess.CalledProcessError as e:
        console.print(f"[red]Evaluation failed![/red]")
        console.print(f"[red]stderr: {e.stderr[:1000]}[/red]")
        return {}


def parse_eval_results(output_dir: Path) -> dict:
    """Parse lm-eval-harness output files."""
    results = {}
    for json_file in output_dir.glob("**/*.json"):
        try:
            data = json.loads(json_file.read_text())
            if "results" in data:
                for task, metrics in data["results"].items():
                    acc_key = "acc_norm,none" if "acc_norm,none" in metrics else "acc,none"
                    if acc_key in metrics:
                        results[task] = metrics[acc_key] * 100  # Convert to percentage
        except (json.JSONDecodeError, KeyError):
            continue
    return results


def display_results(results: dict, show_baselines: bool = False):
    """Display evaluation results in a formatted table."""
    table = Table(title="Evaluation Results")
    table.add_column("Benchmark", style="cyan")
    table.add_column("Your Model", style="bold green")

    if show_baselines:
        for name in BASELINES:
            table.add_column(name, style="dim")

    for benchmark in FULL_BENCHMARKS:
        row = [benchmark]

        if benchmark in results:
            score = results[benchmark]
            # Color code based on quality
            if score > BASELINES["GPT-2 124M"].get(benchmark, 0):
                row.append(f"[bold green]{score:.1f}%[/bold green]")
            else:
                row.append(f"[yellow]{score:.1f}%[/yellow]")
        else:
            row.append("—")

        if show_baselines:
            for name, baseline in BASELINES.items():
                row.append(f"{baseline.get(benchmark, 0):.1f}%")

        table.add_row(*row)

    console.print(table)

    # Overall assessment
    if results:
        avg_score = sum(results.values()) / len(results)
        console.print(f"\n  Average score: {avg_score:.1f}%")

        gpt2_avg = sum(BASELINES["GPT-2 124M"].get(b, 0) for b in results) / len(results)
        if avg_score > gpt2_avg:
            console.print(f"  [green]Outperforms GPT-2 124M (avg {gpt2_avg:.1f}%)[/green]")
        else:
            console.print(f"  [yellow]Below GPT-2 124M (avg {gpt2_avg:.1f}%) — expected if undertrained[/yellow]")


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained LLM")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint directory",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run only HellaSwag (faster)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Show comparison with baseline models",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Evaluation batch size",
    )
    args = parser.parse_args()

    console.print("[bold]=" * 50)
    console.print("[bold]  LLM Evaluation")
    console.print("[bold]=" * 50)

    # Convert checkpoint if needed
    model_path = convert_checkpoint_if_needed(args.checkpoint)

    # Select benchmarks
    benchmarks = QUICK_BENCHMARKS if args.quick else FULL_BENCHMARKS

    # Run evaluation
    results = run_evaluation(model_path, benchmarks, args.batch_size)

    # Display results
    if results:
        display_results(results, show_baselines=args.compare)

        # Save results
        results_file = Path("out/eval/results_summary.json")
        results_file.write_text(json.dumps(results, indent=2))
        console.print(f"\n  Results saved to: {results_file}")
    else:
        console.print("[yellow]No results to display. Check error output above.[/yellow]")


if __name__ == "__main__":
    main()
