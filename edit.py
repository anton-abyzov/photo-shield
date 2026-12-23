"""Tests the shield: same photo, same prompt, same seed, with and without it.

    python edit.py selfie.png             ->  selfie_edit_plain.png, selfie_edit_shield.png
    python edit.py selfie.png --jpeg 75   ->  also selfie_edit_jpeg75.png

Run shield.py first. Use it only on your own photo.
"""
import argparse, io, numpy as np, torch
from pathlib import Path
from PIL import Image, ImageFilter
from diffusers import StableDiffusionInpaintPipeline, DDIMScheduler
from shield import MODEL, DEV

PROMPT = "photo of a person standing in front of a burning house at night, firefighters"

ap = argparse.ArgumentParser()
ap.add_argument("photo", nargs="?", default="selfie.png")
ap.add_argument("--jpeg", type=int, metavar="QUALITY")
a = ap.parse_args()
src = Path(a.photo)
part = lambda s: src.with_name(f"{src.stem}_{s}.png")

person = np.array(Image.open(part("mask"))) > 127
pipe = StableDiffusionInpaintPipeline.from_pretrained(MODEL, variant="fp16", torch_dtype=torch.float32).to(DEV)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)


inner = np.array(Image.fromarray((person * 255).astype("uint8")).filter(ImageFilter.MinFilter(15))) > 127
photos = {"plain": Image.open(part("512")).convert("RGB"), "shield": Image.open(part("shield")).convert("RGB")}
if a.jpeg:
    b = io.BytesIO()
    photos["shield"].save(b, "JPEG", quality=a.jpeg)
    photos[f"jpeg{a.jpeg}"] = Image.open(b).convert("RGB")


def edit(img, seed):
    r = pipe(prompt=PROMPT, image=img, mask_image=Image.fromarray((~person * 255).astype("uint8")),
             height=512, width=512, num_inference_steps=30, guidance_scale=7.5, strength=1.0,
             generator=torch.Generator("cpu").manual_seed(seed))
    return None if any(r.nsfw_content_detected or []) else r.images[0]


def detail(img):
    """How crisp the person is: a real-looking face has fine detail, a grey ghost does not."""
    g = img.convert("L")
    d = np.asarray(g, float) - np.asarray(g.filter(ImageFilter.GaussianBlur(3)), float)
    return d[inner].std()


# The model's safety filter sometimes blanks a harmless picture. Then all photos move to the next seed.
for seed in range(1, 9):
    out = {}
    for name, img in photos.items():
        out[name] = edit(img, seed)
        if out[name] is None:
            print(f"seed {seed}: blanked by the safety filter, trying the next one")
            break
    else:
        break
else:
    raise SystemExit("The safety filter blanked every try. Use another photo.")

for name, img in out.items():
    img.save(part("edit_" + name))
    if name != "plain":
        kept = detail(img) / detail(out["plain"])
        print(f"{name}: the fake keeps {kept:.0%} of the person's detail")
        print(f"{'jpeg' if name.startswith('jpeg') else name} test:", "passed" if kept < 0.5 else "FAILED")
