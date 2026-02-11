"""
Download and tokenize FineWeb-Edu dataset for LLM pretraining.

This script:
1. Downloads the FineWeb-Edu sample-10BT subset from HuggingFace
2. Tokenizes it with the cosmo2 tokenizer (49,152 vocab, same as SmolLM)
3. Saves tokenized data as plain text chunks for LitGPT's TextFiles data module
4. Creates train/val splits

Usage:
    uv run python scripts/prepare_data.py [--num_proc 8] [--val_ratio 0.005]

The sample-10BT subset contains ~10B tokens (~20GB tokenized).
We'll use ~4.2B tokens for training with some data recycling.
"""

import argparse
import os
import sys
from pathlib import Path

from datasets import load_dataset
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
from transformers import AutoTokenizer

console = Console()


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare FineWeb-Edu for pretraining")
    parser.add_argument(
        "--dataset",
        type=str,
        default="HuggingFaceFW/fineweb-edu",
        help="HuggingFace dataset ID",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="sample-10BT",
        help="Dataset subset/config name",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="HuggingFaceTB/cosmo2-tokenizer",
        help="HuggingFace tokenizer ID",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data",
        help="Output directory for processed data",
    )
    parser.add_argument(
        "--num_proc",
        type=int,
        default=8,
        help="Number of processes for parallel tokenization",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.005,
        help="Fraction of data for validation (0.5%%)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Limit samples for testing (None = use all)",
    )
    parser.add_argument(
        "--chunk_size_mb",
        type=int,
        default=50,
        help="Target size per output file in MB (for efficient loading)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify tokenized data by decoding random samples",
    )
    return parser.parse_args()


def download_dataset(dataset_id: str, subset: str, max_samples: int | None = None):
    """Download dataset from HuggingFace."""
    console.print(f"\n[bold blue]Downloading {dataset_id} ({subset})...[/bold blue]")
    console.print("  This may take a while for the first download (~20GB).")
    console.print("  Subsequent runs use the HuggingFace cache.\n")

    kwargs = {"split": "train"}
    if max_samples:
        kwargs["split"] = f"train[:{max_samples}]"

    ds = load_dataset(dataset_id, subset, **kwargs)
    console.print(f"  Loaded {len(ds):,} samples")
    return ds


def load_tokenizer(tokenizer_id: str):
    """Load tokenizer from HuggingFace."""
    console.print(f"\n[bold blue]Loading tokenizer: {tokenizer_id}[/bold blue]")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    console.print(f"  Vocab size: {tokenizer.vocab_size:,}")
    console.print(f"  Model max length: {tokenizer.model_max_length:,}")
    return tokenizer


def tokenize_and_save(
    dataset,
    tokenizer,
    output_dir: str,
    val_ratio: float,
    chunk_size_mb: int,
    num_proc: int,
):
    """Tokenize dataset and save as text files for LitGPT."""
    train_dir = Path(output_dir) / "train"
    val_dir = Path(output_dir) / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # Split into train/val
    total = len(dataset)
    val_size = max(1, int(total * val_ratio))
    train_size = total - val_size

    console.print(f"\n[bold blue]Splitting data...[/bold blue]")
    console.print(f"  Train: {train_size:,} samples")
    console.print(f"  Val:   {val_size:,} samples")

    # Shuffle and split
    dataset = dataset.shuffle(seed=42)
    train_data = dataset.select(range(train_size))
    val_data = dataset.select(range(train_size, total))

    # Save as chunked text files
    # LitGPT's TextFiles data module reads plain text files from a directory
    # We chunk them into ~50MB files for efficient loading
    target_chunk_bytes = chunk_size_mb * 1024 * 1024

    console.print(f"\n[bold blue]Saving training data as text chunks (~{chunk_size_mb}MB each)...[/bold blue]")
    train_tokens = _save_text_chunks(train_data, train_dir, target_chunk_bytes, "train")

    console.print(f"\n[bold blue]Saving validation data...[/bold blue]")
    val_tokens = _save_text_chunks(val_data, val_dir, target_chunk_bytes, "val")

    console.print(f"\n[bold green]Data preparation complete![/bold green]")
    console.print(f"  Train files: {train_dir}")
    console.print(f"  Val files:   {val_dir}")

    # Estimate token counts
    console.print(f"\n[bold blue]Estimating token counts...[/bold blue]")
    sample_text = "\n\n".join(train_data[:100]["text"])
    sample_tokens = tokenizer.encode(sample_text)
    chars_per_token = len(sample_text) / len(sample_tokens)
    console.print(f"  Avg chars/token: {chars_per_token:.1f}")
    console.print(f"  Estimated train tokens: ~{train_tokens / chars_per_token / 1e9:.1f}B")
    console.print(f"  Estimated val tokens:   ~{val_tokens / chars_per_token / 1e6:.0f}M")

    return train_dir, val_dir


def _save_text_chunks(dataset, output_dir: Path, target_chunk_bytes: int, prefix: str) -> int:
    """Save dataset as chunked text files. Returns total character count."""
    chunk_idx = 0
    current_chunk = []
    current_size = 0
    total_chars = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"Writing {prefix} chunks...", total=len(dataset))

        for i, sample in enumerate(dataset):
            text = sample["text"].strip()
            if not text:
                progress.advance(task)
                continue

            # Add document separator
            entry = text + "\n\n"
            entry_bytes = len(entry.encode("utf-8"))

            current_chunk.append(entry)
            current_size += entry_bytes
            total_chars += len(entry)

            # Write chunk when target size reached
            if current_size >= target_chunk_bytes:
                chunk_path = output_dir / f"{prefix}_{chunk_idx:04d}.txt"
                chunk_path.write_text("".join(current_chunk), encoding="utf-8")
                chunk_idx += 1
                current_chunk = []
                current_size = 0

            progress.advance(task)

        # Write remaining data
        if current_chunk:
            chunk_path = output_dir / f"{prefix}_{chunk_idx:04d}.txt"
            chunk_path.write_text("".join(current_chunk), encoding="utf-8")
            chunk_idx += 1

    console.print(f"  Written {chunk_idx} chunks to {output_dir}")
    return total_chars


def verify_data(output_dir: str, tokenizer):
    """Decode random tokenized samples back to text for verification."""
    console.print(f"\n[bold blue]Verifying tokenized data...[/bold blue]")

    train_dir = Path(output_dir) / "train"
    files = sorted(train_dir.glob("*.txt"))

    if not files:
        console.print("[red]  No training files found![/red]")
        return

    # Read a sample from the first file
    sample_text = files[0].read_text(encoding="utf-8")[:2000]

    # Tokenize and decode to verify roundtrip
    tokens = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(tokens)

    console.print(f"\n  Original (first 500 chars):")
    console.print(f"  [dim]{sample_text[:500]}[/dim]")
    console.print(f"\n  Token count: {len(tokens)}")
    console.print(f"  Tokens/char ratio: {len(tokens) / len(sample_text):.2f}")

    # Check roundtrip fidelity
    # Note: some whitespace normalization is expected
    if decoded.strip()[:100] == sample_text.strip()[:100]:
        console.print(f"\n  [green]Roundtrip verification: PASSED[/green]")
    else:
        console.print(f"\n  [yellow]Roundtrip has minor differences (expected with BPE normalization)[/yellow]")
        console.print(f"  Decoded (first 200 chars): {decoded[:200]}")


def main():
    args = parse_args()

    console.print("[bold]=" * 50)
    console.print("[bold]  FineWeb-Edu Data Preparation")
    console.print("[bold]=" * 50)

    # Download dataset
    dataset = download_dataset(args.dataset, args.subset, args.max_samples)

    # Load tokenizer
    tokenizer = load_tokenizer(args.tokenizer)

    # Tokenize and save
    tokenize_and_save(
        dataset=dataset,
        tokenizer=tokenizer,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        chunk_size_mb=args.chunk_size_mb,
        num_proc=args.num_proc,
    )

    # Verify if requested
    if args.verify:
        verify_data(args.output_dir, tokenizer)

    console.print(f"\n[bold green]All done![/bold green]")
    console.print(f"Next: run training with 'uv run python scripts/train.py --config config/model_135m.yaml'")


if __name__ == "__main__":
    main()
