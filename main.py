"""
Image generation using Nunchaku (4-bit quantized FLUX) on Modal.

Usage:
    uv run modal run main.py --prompt "your prompt" --output "image.png" --steps 4
"""

import modal

app = modal.App("nunchaku-image-gen")

# Cache for HuggingFace model files
cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)

# Container image with dependencies
image = modal.Image.debian_slim(python_version="3.11").uv_pip_install(
    "torch>=2.5",
    "diffusers",
    "transformers",
    "accelerate",
    "sentencepiece",
    "huggingface_hub",
    "https://github.com/nunchaku-tech/nunchaku/releases/download/v0.3.1/nunchaku-0.3.1+torch2.7-cp311-cp311-linux_x86_64.whl",
)


@app.cls(
    image=image,
    gpu="A100",
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/root/.cache/huggingface": cache_vol},
    timeout=600,
)
class ImageGenerator:
    """Loads model once on container start, reuses for subsequent requests."""

    @modal.enter()
    def load_model(self):
        import torch
        from diffusers import FluxPipeline
        from nunchaku import NunchakuFluxTransformer2dModel
        from nunchaku.utils import get_precision

        precision = get_precision()
        print(f"Loading model (precision: {precision})...")

        transformer = NunchakuFluxTransformer2dModel.from_pretrained(
            f"nunchaku-tech/nunchaku-flux.1-schnell/svdq-{precision}_r32-flux.1-schnell.safetensors"
        )

        self.pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-schnell",
            transformer=transformer,
            torch_dtype=torch.bfloat16,
        ).to("cuda")

        cache_vol.commit()
        print("Model ready!")

    @modal.method()
    def generate(self, prompt: str, num_inference_steps: int = 4) -> bytes:
        import io
        import time

        print(f"Generating: {prompt[:50]}...")
        start = time.time()

        result = self.pipe(
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=0,
            height=1024,
            width=1024,
        )

        print(f"Done in {time.time() - start:.2f}s")

        buf = io.BytesIO()
        result.images[0].save(buf, format="PNG")
        return buf.getvalue()


@app.local_entrypoint()
def main(
    prompt: str = "A majestic mountain landscape at sunset with a crystal clear lake",
    output: str = "output.png",
    steps: int = 4,
):
    """Generate an image and save to local disk."""
    print("Starting...")
    image_bytes = ImageGenerator().generate.remote(prompt, steps)

    with open(output, "wb") as f:
        f.write(image_bytes)

    print(f"✅ Saved to {output}")
