# Train a Small LLM from Scratch

**Goal:** Learn the full LLM training pipeline end-to-end by training a ~1B parameter model from scratch on publicly available data, using DigitalOcean GPU Droplets within a **$200 budget** and **1-week timeframe**.

## Why This Project?

Understanding LLM training from the ground up — tokenization, architecture, loss curves, checkpointing, evaluation — gives you deep intuition that no tutorial can match. A 1B model is ambitious on this budget but achievable with careful planning.

---

## Architecture

A SmolLM-style Transformer with modern design choices:

| Component | Value | Why |
|-----------|-------|-----|
| **Parameters** | ~1.0–1.1B | Largest that fits comfortably in 48GB VRAM with Adam |
| **Layers** | 22 | SmolLM2 research sweet spot for this param count |
| **Hidden dim** | 2048 | Balances depth vs width |
| **Attention heads** | 16 query, 4 KV (GQA) | 4x KV cache savings during inference |
| **FFN hidden** | 5632 | ~2.75x hidden (standard ratio) |
| **Context length** | 2048 tokens | Sufficient for educational text |
| **Positional encoding** | RoPE (base 10000) | Standard in modern LLMs, no learned embeddings |
| **Normalization** | RMSNorm (eps=1e-5) | Faster than LayerNorm, skips centering step |
| **Embedding tying** | Yes | Shares input/output matrices, saves ~100M params |
| **Bias terms** | None | Modern practice, marginal quality difference |

```
                    ┌──────────────┐
                    │  Input Tokens │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │  Embeddings   │  (49,152 × 2048, shared with output)
                    │  + RoPE       │
                    └──────┬───────┘
                           │
               ╔═══════════▼═══════════╗
               ║   × 22 Layers         ║
               ║                       ║
               ║  ┌─────────────────┐  ║
               ║  │    RMSNorm      │  ║
               ║  │  GQA Attention  │  ║  16 query heads, 4 KV heads
               ║  │  (+ residual)   │  ║
               ║  └────────┬────────┘  ║
               ║  ┌────────▼────────┐  ║
               ║  │    RMSNorm      │  ║
               ║  │  SwiGLU FFN     │  ║  2048 → 5632 → 2048
               ║  │  (+ residual)   │  ║
               ║  └────────┬────────┘  ║
               ╚═══════════╪═══════════╝
                           │
                    ┌──────▼───────┐
                    │   RMSNorm     │
                    │   LM Head     │  (tied with embeddings)
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │  Logits       │  (49,152 vocab)
                    └──────────────┘
```

---

## Dataset

| Property | Value |
|----------|-------|
| **Source** | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) `sample-10BT` |
| **What it is** | High-quality educational web content filtered by an LLM-based quality classifier |
| **Why this one** | SmolLM models were trained on it — proven to produce strong small models |
| **Size** | 10B tokens (~20GB tokenized) |
| **We use** | ~4.2B tokens (with data recycling from the 10B pool) |
| **Tokenizer** | [cosmo2-tokenizer](https://huggingface.co/HuggingFaceTB/cosmo2-tokenizer) (49,152 vocab, BPE) |
| **License** | CC-BY (open) |

---

## Budget & GPU Strategy

### DigitalOcean GPU Droplet Options

| GPU | VRAM | $/hr | Hours for $200 | Best For |
|-----|------|------|-----------------|----------|
| **RTX 4000 Ada** | 20GB | $0.76 | ~263 hrs | Data prep, small test runs |
| **L40S** | 48GB | $1.57 | ~127 hrs | Main training (1B fits comfortably) |
| H100 | 80GB | $3.39 | ~59 hrs | Too expensive for this budget |

### Spending Plan

| Phase | GPU | Hours | Cost |
|-------|-----|-------|------|
| Data prep + test run (135M) | RTX 4000 Ada | 8 hrs | $6 |
| Main 1B training | L40S | 105 hrs | $165 |
| Evaluation + experiments | RTX 4000 Ada | 8 hrs | $6 |
| **Buffer for restarts** | — | — | **$23** |
| **Total** | | | **$200** |

### Why L40S for Main Training?

- 48GB VRAM comfortably fits 1B model + Adam optimizer (~18–20GB needed)
- No OOM crashes = no wasted hours
- ~10–12k tokens/sec throughput for 1B model
- 105 hours × 11k tok/s ≈ **4.2B training tokens**
- That's ~4 tokens/parameter — undertrained by Chinchilla standards (20x) but produces coherent text and is excellent for learning

---

## Training Configuration

### Hyperparameters

| Parameter | 135M (test) | 1B (main) | Why |
|-----------|:-----------:|:---------:|-----|
| Global batch size | 128 | 512 | Larger = more stable gradients, ~1M tokens/step |
| Micro batch size | 16 | 4 | Per-GPU batch, limited by VRAM |
| Gradient accumulation | 8 | 128 | `global / micro`, computed automatically |
| Learning rate | 6e-4 | 3e-4 | Smaller models tolerate higher LR |
| LR schedule | Cosine | Cosine | Smooth decay after warmup |
| Warmup steps | 200 | 2,000 | Prevents early training instability |
| Weight decay | 0.1 | 0.1 | Regularization (standard for LLMs) |
| Precision | bf16 | bf16 | 2x memory savings, more stable than fp16 |
| Gradient clipping | 1.0 | 1.0 | Prevents gradient explosions |
| Max tokens | 500M | 4.2B | Test vs full training budget |
| Checkpoint interval | 500 | 5,000 | Every ~30min (test) or ~3hrs (main) |

### Memory Budget (1B model, bf16)

| Component | Memory |
|-----------|--------|
| Model weights | ~2.2 GB |
| Adam optimizer (2 states × fp32) | ~8.8 GB |
| Gradients | ~2.2 GB |
| Activations (with grad checkpointing) | ~3–5 GB |
| **Total** | **~16–18 GB** |
| L40S headroom | ~30 GB free |

---

## Day-by-Day Schedule

### Day 1: Environment Setup + Data Prep
**GPU:** CPU droplet + RTX 4000 Ada (2 hrs) — **~$3**

```bash
# On the droplet
git clone <this-repo> && cd small-llm
bash scripts/setup_env.sh
wandb login
uv run python scripts/prepare_data.py --verify
```

**What you'll learn:** How BPE tokenization works, vocab size tradeoffs, why text becomes numbers.

### Day 2: Test Run with 135M Model
**GPU:** RTX 4000 Ada (6 hrs) — **~$5**

```bash
uv run python scripts/train.py --config config/model_135m.yaml
uv run python scripts/generate_samples.py --checkpoint out/pretrain/smollm-135m/final
uv run python scripts/evaluate.py --checkpoint out/pretrain/smollm-135m/final --quick
```

**What you'll learn:** Loss curves, learning rate warmup, how perplexity relates to text quality, what gradient norms tell you.

**Verify:** Loss drops from ~11 to ~4 within 1000 steps. Generated text goes from gibberish to grammatical.

### Day 3: Launch 1B Training
**GPU:** L40S starts (runs continuously) — **~$38/day**

```bash
tmux new -s training
uv run python scripts/train.py --config config/model_1b.yaml --dry-run  # Check memory first
bash scripts/resume_training.sh config/model_1b.yaml
```

**What you'll learn:** Mixed precision (bf16), gradient checkpointing, why Adam needs 12 bytes/param.

**Verify:** First 500 steps — loss decreases smoothly, no NaN gradients.

### Days 4–5: Training Continues
**GPU:** L40S running — **~$75 total**

Monitor via WandB dashboard 2–3x/day. Generate samples every 10k steps.

| Milestone | Tokens | Expected Loss | Text Quality |
|-----------|--------|---------------|--------------|
| Day 4 end (~50 hrs) | ~2B | 3.5–4.0 | Somewhat coherent |
| Day 5 end (~75 hrs) | ~3B | 3.0–3.5 | Grammatically correct |

**What you'll learn:** Scaling laws — loss decreases logarithmically with tokens. More data always helps.

### Day 6: Final Training + Wrap Up
**GPU:** L40S for remaining hours — **~$52**

Training reaches ~4.2B tokens. Final loss expected: **~2.8–3.2**.

**Shut down L40S immediately when done** to save budget.

### Day 7: Evaluation + Export
**GPU:** RTX 4000 Ada (8 hrs) — **~$7**

```bash
uv run python scripts/evaluate.py --checkpoint out/pretrain/smollm-1b/final --compare
uv run python scripts/export_model.py --checkpoint out/pretrain/smollm-1b/final \
    --quantize int8 --test --push_to_hub your-username/smollm-1b-scratch
```

### Expected Benchmarks (1B, ~4B tokens)

| Benchmark | Expected | Random | GPT-2 124M | SmolLM 360M |
|-----------|:--------:|:------:|:----------:|:-----------:|
| HellaSwag | 42–48% | 25% | 31.6% | 38% |
| ARC-Easy | 50–58% | 25% | 43.7% | 52% |
| PIQA | 68–73% | 50% | 62.9% | 70% |
| WinoGrande | 52–56% | 50% | 51.3% | 52.5% |

---

## Project Structure

```
small-llm/
├── config/
│   ├── model_135m.yaml          # Test model (12 layers, 768 hidden, ~135M params)
│   └── model_1b.yaml            # Main model (22 layers, 2048 hidden, ~1.1B params)
├── scripts/
│   ├── setup_env.sh             # Full environment setup (uv, torch, litgpt, wandb)
│   ├── prepare_data.py          # Download FineWeb-Edu + chunk as text files
│   ├── train.py                 # GPU info, memory estimates, launches litgpt pretrain
│   ├── resume_training.sh       # Auto-resume with 3 retries + timestamped logs
│   ├── evaluate.py              # lm-eval-harness benchmarks with baseline comparison
│   ├── generate_samples.py      # Generate text from checkpoints to track quality
│   └── export_model.py          # Convert to HF format, quantize INT8/INT4, upload Hub
├── notebooks/
│   └── analysis.ipynb           # Loss curves, LR schedule, throughput, scaling laws
├── data/                        # Created by prepare_data.py
│   ├── train/                   # Chunked text files (~50MB each)
│   └── val/                     # Validation split (0.5%)
├── out/                         # Created by training
│   ├── pretrain/                # Model checkpoints
│   ├── eval/                    # Benchmark results
│   └── hf_model/                # Exported HuggingFace model
└── README.md
```

---

## Training Framework

**[LitGPT](https://github.com/Lightning-AI/litgpt)** — Lightning AI's production-ready LLM toolkit.

Why LitGPT:
- Built-in Flash Attention v2, FSDP, gradient checkpointing, bf16
- WandB integration for monitoring
- Checkpoint resume with `--resume auto`
- `convert_to_huggingface` for easy export
- Actively maintained (v0.5.12+, Dec 2025)

---

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| **OOM crash** | L40S (48GB), gradient checkpointing, micro_batch=4. Test with 135M first. |
| **Loss divergence (NaN)** | bf16 (more stable than fp16), grad_clip=1.0, warmup=2000 steps. Roll back to last checkpoint. |
| **Droplet preemption** | DO on-demand droplets are NOT preempted (unlike spot instances). |
| **SSH disconnection** | Run training in `tmux` session. `resume_training.sh` handles restarts. |
| **Data corruption** | Verify tokenized data with `--verify` flag before training. |
| **Over budget** | $23 buffer. Monitor at [cloud.digitalocean.com/billing](https://cloud.digitalocean.com/billing). Kill droplet when done. |
| **Poor model quality** | 4B tokens on 1B params is undertrained. Acceptable for learning. Improve with instruction fine-tuning. |

### Checkpoint Strategy

- Save every 5,000 steps (~3 hours of training)
- Keep last 3 local checkpoints (each ~8GB for 1B model)
- Back up milestone checkpoints to DO Spaces (object storage)
- `resume_training.sh` handles automatic restart from latest checkpoint

---

## What You Can Build After Training

### Base Model (immediately usable)
1. **Text completion engine** — autocomplete for writing, code
2. **Embedding extractor** — use hidden states for semantic search, RAG, clustering
3. **Text classifier** — fine-tune last layer for sentiment/intent/topic
4. **Educational tool** — probe what the model actually learned

### After Instruction Fine-Tuning (~$5–10 extra)
5. **Domain-specific Q&A chatbot** — fine-tune on your domain's data
6. **Local/private AI assistant** — runs on laptop, no API costs, full privacy
7. **Code completion** — fine-tune on code data
8. **Summarization tool** — fine-tune on summary pairs

### Research & Portfolio
9. **Training analysis blog post** — document the journey with loss curves, samples, insights
10. **Model merging experiments** — merge with other small models
11. **Distillation target** — distill knowledge from a larger model
12. **Alignment experiments** — try DPO/RLHF at small scale

---

## Key Educational Takeaways

| Topic | What You'll Learn |
|-------|-------------------|
| **Tokenization** | How BPE works, why vocab size matters, subword vs character-level |
| **Transformer architecture** | Attention, FFN, LayerNorm vs RMSNorm, positional encodings, GQA |
| **Training dynamics** | Loss curves, LR scheduling, gradient clipping, warmup |
| **Memory management** | Why Adam needs 12 bytes/param, gradient checkpointing, mixed precision |
| **Scaling laws** | Chinchilla-optimal ratios, diminishing returns, compute-data tradeoffs |
| **Evaluation** | Perplexity, downstream benchmarks, qualitative generation quality |
| **Infrastructure** | GPU provisioning, checkpoint management, monitoring, cost optimization |

---

## Quick Reference

```bash
# Setup
bash scripts/setup_env.sh
wandb login

# Data
uv run python scripts/prepare_data.py --verify

# Test run (135M)
uv run python scripts/train.py --config config/model_135m.yaml

# Main training (1B, in tmux)
tmux new -s training
bash scripts/resume_training.sh config/model_1b.yaml

# Monitor (from another terminal)
# Check WandB dashboard or:
tail -f logs/training_*.log

# Generate samples
uv run python scripts/generate_samples.py --checkpoint out/pretrain/smollm-1b/final

# Evaluate
uv run python scripts/evaluate.py --checkpoint out/pretrain/smollm-1b/final --compare

# Export
uv run python scripts/export_model.py --checkpoint out/pretrain/smollm-1b/final \
    --quantize int8 --test --push_to_hub your-username/smollm-1b-scratch

# Dry run (memory + cost estimates only)
uv run python scripts/train.py --config config/model_1b.yaml --dry-run
```
