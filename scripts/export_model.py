"""
Export trained model to HuggingFace format and optionally quantize for fast inference.

This script:
1. Converts LitGPT checkpoint to HuggingFace Transformers format
2. Optionally quantizes to INT8 for ~2x smaller size and faster CPU inference
3. Optionally uploads to HuggingFace Hub

Usage:
    # Convert to HuggingFace format
    uv run python scripts/export_model.py \
        --checkpoint out/pretrain/smollm-1b/final \
        --output_dir out/hf_model

    # Convert + quantize to INT8
    uv run python scripts/export_model.py \
        --checkpoint out/pretrain/smollm-1b/final \
        --output_dir out/hf_model \
        --quantize int8

    # Convert + upload to HuggingFace Hub
    uv run python scripts/export_model.py \
        --checkpoint out/pretrain/smollm-1b/final \
        --output_dir out/hf_model \
        --push_to_hub your-username/smollm-1b-scratch
"""

import argparse
import subprocess
import sys
from pathlib import Path

from rich.console import Console

console = Console()


def convert_to_hf(checkpoint_path: str, output_dir: str):
    """Convert LitGPT checkpoint to HuggingFace format."""
    console.print(f"\n[bold blue]Converting to HuggingFace format...[/bold blue]")
    console.print(f"  Input:  {checkpoint_path}")
    console.print(f"  Output: {output_dir}")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "litgpt", "convert_to_huggingface",
        checkpoint_path,
        "--output_dir", output_dir,
    ]

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        console.print(f"[green]  Conversion complete![/green]")

        # Show output file sizes
        total_size = sum(f.stat().st_size for f in output.rglob("*") if f.is_file())
        console.print(f"  Total size: {total_size / 1e9:.2f} GB")

        return output_dir
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Conversion failed: {e.stderr}[/red]")
        sys.exit(1)


def quantize_model(model_dir: str, method: str = "int8"):
    """Quantize model for faster inference."""
    console.print(f"\n[bold blue]Quantizing model ({method})...[/bold blue]")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    console.print("  Loading model...")
    if method == "int8":
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            load_in_8bit=True,
            device_map="auto",
        )
    elif method == "int4":
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype="bfloat16",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            quantization_config=bnb_config,
            device_map="auto",
        )
    else:
        console.print(f"[red]Unknown quantization method: {method}[/red]")
        console.print("  Supported: int8, int4")
        sys.exit(1)

    quantized_dir = f"{model_dir}_{method}"
    Path(quantized_dir).mkdir(parents=True, exist_ok=True)

    console.print(f"  Saving quantized model to {quantized_dir}...")
    model.save_pretrained(quantized_dir)

    # Copy tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    tokenizer.save_pretrained(quantized_dir)

    # Compare sizes
    orig_size = sum(f.stat().st_size for f in Path(model_dir).rglob("*") if f.is_file())
    quant_size = sum(f.stat().st_size for f in Path(quantized_dir).rglob("*") if f.is_file())

    console.print(f"[green]  Quantization complete![/green]")
    console.print(f"  Original size:   {orig_size / 1e9:.2f} GB")
    console.print(f"  Quantized size:  {quant_size / 1e9:.2f} GB")
    console.print(f"  Compression:     {orig_size / quant_size:.1f}x")

    return quantized_dir


def test_inference(model_dir: str):
    """Quick inference test to verify the exported model works."""
    console.print(f"\n[bold blue]Testing inference...[/bold blue]")

    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype="auto",
        device_map="auto",
    )

    generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

    test_prompts = [
        "The meaning of life is",
        "In machine learning,",
    ]

    for prompt in test_prompts:
        result = generator(prompt, max_new_tokens=50, do_sample=True, temperature=0.8)
        generated = result[0]["generated_text"]
        console.print(f"\n  [cyan]Prompt:[/cyan] {prompt}")
        console.print(f"  [green]Output:[/green] {generated}")

    console.print(f"\n[green]  Inference test passed![/green]")


def push_to_hub(model_dir: str, repo_id: str):
    """Upload model to HuggingFace Hub."""
    console.print(f"\n[bold blue]Uploading to HuggingFace Hub: {repo_id}[/bold blue]")

    from huggingface_hub import HfApi

    api = HfApi()

    try:
        api.create_repo(repo_id, exist_ok=True)
        api.upload_folder(
            folder_path=model_dir,
            repo_id=repo_id,
            commit_message="Upload pretrained SmolLM-1B model (trained from scratch)",
        )
        console.print(f"[green]  Uploaded to: https://huggingface.co/{repo_id}[/green]")
    except Exception as e:
        console.print(f"[red]Upload failed: {e}[/red]")
        console.print("  Make sure you're logged in: 'huggingface-cli login'")


def main():
    parser = argparse.ArgumentParser(description="Export model to HuggingFace format")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to LitGPT checkpoint",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="out/hf_model",
        help="Output directory for HuggingFace model",
    )
    parser.add_argument(
        "--quantize",
        type=str,
        choices=["int8", "int4"],
        default=None,
        help="Quantization method",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run inference test after conversion",
    )
    parser.add_argument(
        "--push_to_hub",
        type=str,
        default=None,
        help="HuggingFace Hub repo ID (e.g., 'username/model-name')",
    )
    args = parser.parse_args()

    console.print("[bold]=" * 50)
    console.print("[bold]  Model Export")
    console.print("[bold]=" * 50)

    # Step 1: Convert to HuggingFace format
    hf_dir = convert_to_hf(args.checkpoint, args.output_dir)

    # Step 2: Quantize (optional)
    if args.quantize:
        quantize_model(hf_dir, args.quantize)

    # Step 3: Test inference
    if args.test:
        test_inference(hf_dir)

    # Step 4: Push to Hub (optional)
    if args.push_to_hub:
        push_to_hub(hf_dir, args.push_to_hub)

    console.print(f"\n[bold green]Export complete![/bold green]")
    console.print(f"  Model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
