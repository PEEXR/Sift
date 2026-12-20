"""VLM drag race: describe the same screenshots via a llama-server, time it, append jsonl (resumable).

Usage: race.py PORT OUT.jsonl   (LIMIT env = number of images, default 400: 50 device examples + 350 random)
"""
import base64, io, json, os, random, sys, time
import urllib.request
from pathlib import Path
from PIL import Image

P0 = Path("/home/peexr/Work/Sift/tools/phase0/data")
PROMPT = (  # same as DESCRIBE_PROMPT in tools/finetune/kaggle/sift_train.py
    "Describe in 1 to 3 plain sentences everything visible in this image: "
    "the type of screen or photo, topic, any embedded photo or meme, "
    "app-like context, and language. Stick strictly to what is visible with no speculation."
)


def subset():
    ex = json.load(open(P0 / "device_examples.json"))
    exf = sorted({f for v in ex.values() for f in v})
    labeled = [json.loads(l)["file"] for l in open(P0 / "labels.jsonl")]
    rest = sorted(set(labeled) - set(exf))
    random.Random(0).shuffle(rest)
    return exf + rest[:350]


def b64(path):
    im = Image.open(path).convert("RGB")
    if max(im.size) > 1024:
        im.thumbnail((1024, 1024), Image.LANCZOS)  # same cap as the Kaggle describe stage
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def ask(port, img_b64):
    body = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            {"type": "text", "text": PROMPT}]}],
        "max_tokens": 96, "temperature": 0, "repeat_penalty": 1.1, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    return d["choices"][0]["message"]["content"], d.get("usage", {})


def main():
    port, out = sys.argv[1], Path(sys.argv[2])
    done = {json.loads(l)["file"] for l in open(out)} if out.exists() else set()
    files = subset()[: int(os.environ.get("LIMIT", "400"))]
    with open(out, "a") as fo:
        for i, f in enumerate(files):
            if f in done:
                continue
            img = b64(P0 / "screenshots" / f)
            t = time.perf_counter()
            text, usage = ask(port, img)
            dt = time.perf_counter() - t
            fo.write(json.dumps({"file": f, "description": text.strip(), "seconds": dt, "usage": usage}) + "\n"); fo.flush()
            if i % 25 == 0:
                print(f"{i}/{len(files)} {dt:.2f}s | {text.strip()[:120]}", flush=True)


if __name__ == "__main__":
    main()
