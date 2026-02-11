"""
Main training script for pretraining a small LLM from scratch using LitGPT.

This wraps LitGPT's pretrain CLI with our project-specific defaults,
adds monitoring helpers, and handles common failure modes gracefully.

Usage:
    # Test run with 135M model
    uv run python scripts/train.py --config config/model_135m.yaml

    # Full 1B training
    uv run python scripts/train.py --config config/model_1b.yaml

    # Resume from checkpoint
    uv run python scripts/train.py --config config/model_1b.yaml --resume auto

    # Override specific settings
    uv run python scripts/train.py --config config/model_1b.yaml \\
        --train.micro_batch_size 2 --devices 1
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def print_gpu_info():
    """Print GPU information and memory budget."""
    if not torch.cuda.is_available():
        console.print("[red]WARNING: No GPU detected. Training will be extremely slow.[/red]")
        return

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_mem / 1e9
    bf16_ok = torch.cuda.is_bf16_supported()

    table = Table(title="GPU Configuration")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("GPU", gpu_name)
    table.add_row("VRAM", f"{vram_gb:.1f} GB")
    table.add_row("BF16 Support", str(bf16_ok))
    table.add_row("CUDA Version", torch.version.cuda or "N/A")
    table.add_row("PyTorch", torch.__version__)

    console.print(table)

    # Memory budget estimation for 1B model
    if vram_gb >= 40:
        console.print("[green]  L40S detected - 1B model fits comfortably[/green]")
    elif vram_gb >= 16:
        console.print("[yellow]  RTX 4000 Ada range - use 135M model or reduce batch size[/yellow]")
    else:
        console.print("[red]  Limited VRAM - only small test models recommended[/red]")


def estimate_memory(config_path: str):
    """Estimate memory requirements from config."""
    import yaml

    with open(config_path) as f:
        config = yaml.safe_load(f)

    model_cfg = config.get("model_config", {})
    train_cfg = config.get("train", {})

    n_layer = model_cfg.get("n_layer", 22)
    n_embd = model_cfg.get("n_embd", 2048)
    vocab_size = model_cfg.get("vocab_size", 49152)
    intermediate = model_cfg.get("intermediate_size", 5632)
    micro_batch = train_cfg.get("micro_batch_size", 4)
    seq_len = train_cfg.get("max_seq_length", 2048)

    # Rough parameter count estimate
    # Embeddings + n_layer * (attention + FFN) + output head
    embed_params = vocab_size * n_embd
    attn_params = n_layer * (4 * n_embd * n_embd)  # Q, K, V, O projections
    ffn_params = n_layer * (3 * n_embd * intermediate)  # gate, up, down
    norm_params = n_layer * 2 * n_embd  # 2 norms per layer
    total_params = embed_params + attn_params + ffn_params + norm_params

    # Memory estimates (bf16 = 2 bytes/param)
    model_mem_gb = total_params * 2 / 1e9
    # Adam optimizer: 2 states * 4 bytes each = 8 bytes/param
    optimizer_mem_gb = total_params * 8 / 1e9
    # Gradient: same as model (2 bytes/param in bf16)
    grad_mem_gb = model_mem_gb
    # Activations: rough estimate with gradient checkpointing
    act_mem_gb = micro_batch * seq_len * n_embd * n_layer * 2 / 1e9 * 0.3  # ~30% with grad ckpt

    total_mem_gb = model_mem_gb + optimizer_mem_gb + grad_mem_gb + act_mem_gb

    table = Table(title=f"Memory Estimate ({total_params/1e9:.2f}B params)")
    table.add_column("Component", style="cyan")
    table.add_column("Memory (GB)", style="green")
    table.add_row("Model weights (bf16)", f"{model_mem_gb:.1f}")
    table.add_row("Optimizer states (Adam)", f"{optimizer_mem_gb:.1f}")
    table.add_row("Gradients", f"{grad_mem_gb:.1f}")
    table.add_row("Activations (est.)", f"{act_mem_gb:.1f}")
    table.add_row("[bold]Total (est.)[/bold]", f"[bold]{total_mem_gb:.1f}[/bold]")

    console.print(table)

    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_mem / 1e9
        headroom = vram - total_mem_gb
        if headroom > 5:
            console.print(f"[green]  Headroom: {headroom:.1f} GB - should fit comfortably[/green]")
        elif headroom > 0:
            console.print(f"[yellow]  Headroom: {headroom:.1f} GB - tight, consider reducing batch size[/yellow]")
        else:
            console.print(f"[red]  ESTIMATED OOM: need {total_mem_gb:.1f} GB but only {vram:.1f} GB available[/red]")
            console.print("[red]  Reduce micro_batch_size or use the 135M config[/red]")


def estimate_training_time(config_path: str):
    """Estimate training duration and cost."""
    import yaml

    with open(config_path) as f:
        config = yaml.safe_load(f)

    train_cfg = config.get("train", {})
    max_tokens = train_cfg.get("max_tokens", 4_200_000_000)
    global_batch = train_cfg.get("global_batch_size", 512)
    seq_len = train_cfg.get("max_seq_length", 2048)

    tokens_per_step = global_batch * seq_len
    total_steps = max_tokens / tokens_per_step

    # Throughput estimates by GPU
    gpu_throughput = {
        "RTX 4000 Ada (20GB)": 3_000,   # tokens/sec for 1B model
        "L40S (48GB)": 11_000,           # tokens/sec for 1B model
        "H100 (80GB)": 25_000,           # tokens/sec for 1B model
    }

    gpu_cost = {
        "RTX 4000 Ada (20GB)": 0.76,
        "L40S (48GB)": 1.57,
        "H100 (80GB)": 3.39,
    }

    table = Table(title="Training Time & Cost Estimates")
    table.add_column("GPU", style="cyan")
    table.add_column("Throughput", style="green")
    table.add_column("Time", style="yellow")
    table.add_column("Cost", style="red")

    for gpu, tps in gpu_throughput.items():
        hours = max_tokens / tps / 3600
        cost = hours * gpu_cost[gpu]
        table.add_row(
            gpu,
            f"{tps:,} tok/s",
            f"{hours:.0f} hrs ({hours/24:.1f} days)",
            f"${cost:.0f}",
        )

    console.print(table)
    console.print(f"  Total steps: {total_steps:,.0f}")
    console.print(f"  Tokens per step: {tokens_per_step:,}")
    console.print(f"  Checkpoints: every {train_cfg.get('save_interval', 5000)} steps")


def run_training(config_path: str, resume: str | None = None, extra_args: list[str] | None = None):
    """Launch LitGPT pretraining."""
    config_path = str(Path(config_path).resolve())

    console.print(Panel(
        f"[bold]Launching LitGPT pretraining[/bold]\n"
        f"Config: {config_path}\n"
        f"Resume: {resume or 'no'}",
        title="Training",
        border_style="green",
    ))

    # Build the litgpt command
    cmd = [
        sys.executable, "-m", "litgpt", "pretrain",
        "--config", config_path,
    ]

    if resume:
        cmd.extend(["--resume", resume])

    if extra_args:
        cmd.extend(extra_args)

    console.print(f"[dim]Command: {' '.join(cmd)}[/dim]\n")

    # Record start time
    start_time = time.time()

    try:
        # Run training as subprocess so we get live output
        process = subprocess.run(
            cmd,
            check=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        console.print(f"\n[red]Training failed after {elapsed/3600:.1f} hours[/red]")
        console.print(f"[red]Exit code: {e.returncode}[/red]")
        console.print("\n[yellow]Troubleshooting:[/yellow]")
        console.print("  - OOM? Reduce micro_batch_size in config")
        console.print("  - NaN loss? Check learning rate, try lower value")
        console.print("  - Data error? Run 'uv run python scripts/prepare_data.py --verify'")
        console.print("  - Resume from checkpoint: add '--resume auto'")
        sys.exit(1)
    except KeyboardInterrupt:
        elapsed = time.time() - start_time
        console.print(f"\n[yellow]Training interrupted after {elapsed/3600:.1f} hours[/yellow]")
        console.print("[yellow]Checkpoints are saved. Resume with '--resume auto'[/yellow]")
        sys.exit(0)

    elapsed = time.time() - start_time
    console.print(f"\n[bold green]Training completed in {elapsed/3600:.1f} hours![/bold green]")


def main():
    parser = argparse.ArgumentParser(
        description="Train a small LLM from scratch",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test with 135M model
  uv run python scripts/train.py --config config/model_135m.yaml

  # Full 1B training
  uv run python scripts/train.py --config config/model_1b.yaml

  # Resume interrupted training
  uv run python scripts/train.py --config config/model_1b.yaml --resume auto

  # Memory check only (no training)
  uv run python scripts/train.py --config config/model_1b.yaml --dry-run
        """,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to model config YAML",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint ('auto' for latest, or path)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only show GPU info and memory estimates, don't train",
    )

    args, extra_args = parser.parse_known_args()

    console.print("[bold]=" * 55)
    console.print("[bold]  Small LLM Training")
    console.print("[bold]=" * 55)

    # Always show GPU info
    print_gpu_info()
    console.print()

    # Show memory estimate
    estimate_memory(args.config)
    console.print()

    # Show time/cost estimate
    estimate_training_time(args.config)
    console.print()

    if args.dry_run:
        console.print("[yellow]Dry run mode — exiting without training.[/yellow]")
        return

    # Launch training
    run_training(args.config, args.resume, extra_args if extra_args else None)


if __name__ == "__main__":
    main()
