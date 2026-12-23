"""Photo shield: hides a pattern in a photo so Stable Diffusion 1.5 can't edit the person in it.

    python shield.py selfie.png        ->  selfie_shield.png (512x512)

An independent, short version of the encoder attack from PhotoGuard (Salman et al., MIT, ICML 2023,
https://github.com/MadryLab/photoguard, MIT License). It is a demo, not protection you can rely on:
saving as JPEG or resizing can remove it, and ChatGPT and Gemini have edited shielded photos anyway.
"""
import sys, numpy as np, torch
from pathlib import Path
from PIL import Image, ImageFilter, ImageOps
from diffusers import AutoencoderKL
from rembg import remove, new_session

MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"
EPS, STEPS = 16, 250          # max change per number (out of 255), number of nudges
DEV = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def to_tensor(img):
    return (torch.from_numpy(np.array(img)).float() / 127.5 - 1).permute(2, 0, 1)[None].to(DEV)


def to_image(x):
    a = ((x[0].detach().cpu().clamp(-1, 1) + 1) * 127.5).round().permute(1, 2, 0)
    return Image.fromarray(a.numpy().astype("uint8"))


def load_square(path):
    return ImageOps.fit(ImageOps.exif_transpose(Image.open(path)).convert("RGB"), (512, 512), Image.LANCZOS)


def person_mask(img):
    """True where the person is."""
    m = remove(img, session=new_session("isnet-general-use"), only_mask=True)
    return np.array(m.point(lambda v: 255 if v > 110 else 0).filter(ImageFilter.MinFilter(3))) > 127


def shield(img, person):
    vae = AutoencoderKL.from_pretrained(MODEL, subfolder="vae", variant="fp16", torch_dtype=torch.float32).to(DEV).requires_grad_(False)
    x, keep = to_tensor(img), torch.from_numpy(person.astype("float32"))[None, None].to(DEV)
    with torch.no_grad():
        grey = vae.encode(torch.zeros_like(x)).latent_dist.mean      # what flat grey looks like to the AI
    eps, d = EPS / 127.5, torch.zeros_like(x)
    for i in range(STEPS):
        d.requires_grad_(True)
        loss = ((vae.encode((x + d) * keep).latent_dist.mean - grey) ** 2).mean()
        g, = torch.autograd.grad(loss, d)
        d = (d - eps / 6 * (1 - i / STEPS) * g.sign()).clamp(-eps, eps)
        d = ((x + d).clamp(-1, 1) - x).detach()
        if i % 50 == 0:
            print(f"step {i:3d}   loss {loss.item():5.2f}", flush=True)
    return to_image(x + d)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python shield.py selfie.png")
    src = Path(sys.argv[1])
    img = load_square(src)
    person = person_mask(img)
    if person.mean() < 0.02:
        sys.exit("No person found in this photo.")
    img.save(src.with_name(src.stem + "_512.png"))
    Image.fromarray((person * 255).astype("uint8")).save(src.with_name(src.stem + "_mask.png"))
    shield(img, person).save(src.with_name(src.stem + "_shield.png"))
    print("shield saved")
