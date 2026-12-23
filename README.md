# Photo shield: free code and family checklist

[По-русски](README.ru.md)

AI can take one photo of you and put you somewhere you never were. This page has two things: what your family can do today, and the code from the video.

## Family checklist

1. Pick a secret word together, in person or on a call. Don't send it in a chat, and don't use a pet's name or anything you've posted.
2. If a scary photo, voice message or video arrives, hang up or stop replying.
3. Call that person yourself, on the number you already have. No answer? Call someone who is with them.
4. Ask for the word. It is one more check, not a replacement for the call. If anything feels off, send nothing.
5. "Don't call", "don't tell anyone" and "send it now" are warning signs. Call anyway.
6. Save the messages and report it. In the US: [ic3.gov](https://www.ic3.gov).
7. Make photos of children and close-up faces visible to friends only.

The FBI gives the same advice on code words and calling first: [alert I-120525-PSA, December 5, 2025](https://www.ic3.gov/PSA/2025/PSA251205).

## The code

It hides a faint pattern in a photo. You barely see it. Stable Diffusion 1.5 reads the person as gray, so its edit turns them into a blur.

You need Python 3.10 to 3.12, about 3 GB for the model, and a Mac with Apple silicon or an NVIDIA card. It can run on a normal processor, but slowly.

```bash
pip install -r requirements.txt
python shield.py selfie.png
python edit.py selfie.png --jpeg 75
```

- `shield.py` saves `selfie_shield.png`, a 512 x 512 shielded copy.
- `edit.py` runs the same edit with and without the shield, then again after saving as JPEG.

Use it on your own photos.

## Where it fails

In our tests the shield worked on both photos in the original PNG. Saving it as JPEG at quality 75, or shrinking it to half size and back, brought the fake back. Social apps usually do both.

It targets one older model. A [March 2026 preprint](https://arxiv.org/abs/2603.13028) reports that ChatGPT-4o, Gemini Pro and others edited protected photos about as well as clean ones.

So treat the code as a way to see how this works. The secret word is what protects your family.

## Credits

The idea comes from [PhotoGuard](https://github.com/MadryLab/photoguard) by Hadi Salman, Alaa Khaddaj, Guillaume Leclerc, Andrew Ilyas and Aleksander Madry at MIT ([paper](https://arxiv.org/abs/2302.06588), ICML 2023, MIT License). This is a separate, shorter version of their encoder attack.

Made by [Anton Abyzov](https://github.com/anton-abyzov). MIT License.
