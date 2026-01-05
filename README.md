# nunchaku-modal

Run [Nunchaku](https://nunchaku.tech/docs/nunchaku/) (4-bit quantized FLUX) on [Modal](https://modal.com) GPUs.

## Setup

```bash
# Clone and install dependencies
git clone https://github.com/your-org/nunchaku-modal.git
cd nunchaku-modal
uv sync

# Authenticate with Modal
uv run modal setup

# Create HuggingFace secret (get token from https://huggingface.co/settings/tokens)
# Token needs "Read access to contents of all public gated repos" permission
uv run modal secret create huggingface HF_TOKEN=hf_your_token_here
```

You must also accept the [FLUX.1-schnell license](https://huggingface.co/black-forest-labs/FLUX.1-schnell).

## Usage

```bash
# Generate with default prompt
uv run modal run main.py

# Custom prompt and output
uv run modal run main.py --prompt "A cyberpunk city at night" --output "city.png"

# More inference steps (higher quality, slower)
uv run modal run main.py --prompt "A cat" --steps 8
```

## How it works

1. Modal spins up an A100 GPU container
2. Nunchaku loads the 4-bit quantized FLUX.1-schnell model (~7GB vs ~24GB for FP16)
3. FLUX generates an image in 4 denoising steps
4. Image bytes are returned and saved locally

Model files are cached in a Modal Volume for faster subsequent cold starts.

## References

- [Nunchaku](https://github.com/nunchaku-tech/nunchaku) - 4-bit inference engine
- [SVDQuant Paper](https://arxiv.org/abs/2411.05007) - The quantization method
- [FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) - Base model
- [Modal](https://modal.com/docs) - Serverless GPU platform
