"""Build a Reel from a topic folder and optionally publish it to Instagram."""
import hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, requests, soundfile as sf
from kokoro_onnx import Kokoro

# Words the voice should pronounce differently
SAY = {"API": "A P I", "JSON": "Jason", "HTTPS": "H T T P S", "HTTP": "H T T P",
       "URL": "U R L", "RESTful": "restful"}
ZOOM = 0.04  # animation strength; try 0.07 for more movement
OUT = Path("build")


def pick_topic():
    if os.getenv("TOPIC"):
        return Path(os.environ["TOPIC"])
    folders = sorted(p for p in Path("queue").iterdir() if p.is_dir())
    return folders[0] if folders else None


def speakable(text):
    for word, spoken in SAY.items():
        text = re.sub(rf"\b{word}\b", spoken, text)
    return text


def music(n, sr):
    t = np.arange(n) / sr
    m = np.zeros(n)
    bar = int(2.4 * sr)
    chords = [(220, 261.63, 329.63), (174.61, 220, 261.63),
              (261.63, 329.63, 392), (196, 246.94, 293.66)]
    for j, s in enumerate(range(0, n, bar)):
        x = t[s:s + bar] - t[s]
        env = np.minimum(1, x / .3) * np.minimum(1, (x[-1] - x) / .3 + .05)
        m[s:s + bar] += sum(np.sin(2 * np.pi * f * x) for f in chords[j % 4]) * env
    fade = np.minimum(1, t) * np.minimum(1, (t[-1] - t) / 2)
    return m * fade / max(np.abs(m).max(), 1e-9)


def captions(line, seconds, path):
    """Write subtitles that reveal words one by one, highlighting the spoken word."""
    words = line.replace("{", "(").replace("}", ")").split()
    # timing is estimated from word length, with extra time for punctuation
    weight = [len(w) + 2 + (6 if w[-1] in ".?!" else 3 if w[-1] in ",:;" else 0) for w in words]
    ends = np.cumsum(weight) / sum(weight) * seconds
    stamp = lambda t: f"0:{int(t // 60):02d}:{t % 60:05.2f}"
    events, first = [], 0
    for i, word in enumerate(words):
        begin = .25 + (ends[i - 1] if i else 0)
        shown = words[first:i] + ["{\\c&H00D7FF&\\fscx112\\fscy112}" + word + "{\\r}"]
        events.append(f"Dialogue: 0,{stamp(begin)},{stamp(.25 + ends[i])},W,,0,0,0,,{' '.join(shown)}")
        if i - first == 3 or word[-1] in ".?!":  # start a new caption
            first = i + 1
    path.write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 0\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, "
        "Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV\n"
        "Style: W,DejaVu Sans,66,&H00FFFFFF,&H00000000,&H80000000,-1,1,6,2,2,80,140,380\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        + "\n".join(events) + "\n", encoding="utf-8")


def build(topic):
    meta = json.loads((topic / "topic.json").read_text(encoding="utf-8"))
    images = sorted((p for p in topic.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")),
                    key=lambda p: [int(x) for x in re.findall(r"\d+", p.stem)])
    if not images or len(images) != len(meta["lines"]):
        sys.exit(f"{topic}: {len(images)} images but {len(meta['lines'])} script lines")
    OUT.mkdir(exist_ok=True)
    tts = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
    voice, parts = [], []
    for i, (img, line) in enumerate(zip(images, meta["lines"])):
        audio, sr = tts.create(speakable(line), voice=meta.get("voice", "af_heart"),
                               speed=1.05, lang="en-us")
        frames = round((len(audio) / sr + .7) * 30)
        d = frames / 30
        clip = np.zeros(frames * sr // 30)
        start = sr // 4
        clip[start:start + len(audio)] = audio[:len(clip) - start]
        voice.append(clip)
        subs = OUT / f"s{i:02d}.ass"
        captions(line, len(audio) / sr, subs)
        # alternate between zooming in and zooming out
        zoom = f"1+{ZOOM}*on/{frames}" if i % 2 == 0 else f"{1 + ZOOM}-{ZOOM}*on/{frames}"
        vf = ("split[a][b];[a]scale=1080:1920:force_original_aspect_ratio=increase,"
              "crop=1080:1920,boxblur=30:3[bg];"
              "[b]scale=1080:1920:force_original_aspect_ratio=decrease[fg];"
              "[bg][fg]overlay=(W-w)/2:(H-h)/2,fps=30,scale=2160:3840,"
              f"zoompan=z='{zoom}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1080x1920:fps=30,"
              f"subtitles={subs.as_posix()},format=yuv420p,fade=t=in:d=0.2,"
              f"fade=t=out:st={d - 0.2}:d=0.2")
        part = OUT / f"s{i:02d}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(img),
                        "-frames:v", str(frames), "-filter_complex", vf,
                        "-c:v", "libx264", "-crf", "20", str(part)], check=True)
        parts.append(f"file '{part.name}'\n")
    v = np.concatenate(voice)
    sf.write(OUT / "mix.wav", v / np.abs(v).max() * .85 + music(len(v), sr) * .09, sr)
    (OUT / "list.txt").write_text("".join(parts))
    video = OUT / "reel.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(OUT / "list.txt"), "-i", str(OUT / "mix.wav"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "60", "-bf", "0",
                    "-flags", "+cgop", "-maxrate", "8M", "-bufsize", "16M",
                    "-af", "loudnorm=I=-15:TP=-1.5", "-ar", "48000", "-ac", "2",
                    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                    "-use_editlist", "0", "-shortest", str(video)], check=True)
    return video, meta["caption"]


def call(method, url, **kw):
    r = requests.request(method, url, timeout=300, **kw)
    if not r.ok:
        sys.exit(f"Instagram API error {r.status_code}: {r.text}")
    return r.json()


def host(video):
    """Upload to Cloudinary so Instagram can download the video from a link."""
    stamp = str(int(time.time()))
    sign = hashlib.sha1(f"timestamp={stamp}{os.environ['CLOUDINARY_SECRET']}".encode()).hexdigest()
    with video.open("rb") as f:
        r = requests.post(
            f"https://api.cloudinary.com/v1_1/{os.environ['CLOUDINARY_CLOUD']}/video/upload",
            data={"api_key": os.environ["CLOUDINARY_KEY"], "timestamp": stamp, "signature": sign},
            files={"file": f}, timeout=300)
    if not r.ok:
        sys.exit(f"Cloudinary error {r.status_code}: {r.text}")
    return r.json()["secure_url"]


def publish(video, caption):
    keep = iter(range(5))
    caption = re.sub(r"#\w+", lambda m: m[0] if next(keep, None) is not None else "", caption)
    token, user = os.environ["IG_TOKEN"], os.environ["IG_USER_ID"]
    api = f"https://graph.facebook.com/{os.getenv('GRAPH_VERSION') or 'v24.0'}"
    auth = {"Authorization": f"OAuth {token}"}
    box = call("post", f"{api}/{user}/media", headers=auth,
               data={"media_type": "REELS", "video_url": host(video), "caption": caption})["id"]
    for _ in range(40):
        state = call("get", f"{api}/{box}", headers=auth, params={"fields": "status_code,status"})
        print(state)
        if state["status_code"] == "FINISHED":
            break
        if state["status_code"] in ("ERROR", "EXPIRED"):
            sys.exit("Instagram could not process the video")
        time.sleep(15)
    else:
        sys.exit("Timed out waiting for Instagram")
    print("Published:", call("post", f"{api}/{user}/media_publish", headers=auth,
                             data={"creation_id": box})["id"])


if __name__ == "__main__":
    topic = pick_topic()
    if topic is None:
        sys.exit("Queue is empty: add a topic folder to queue/")
    video, caption = build(topic)
    if os.getenv("PUBLISH") == "true":
        if topic.parent.name != "queue":
            sys.exit("Only topics inside queue/ can be published")
        publish(video, caption)
        shutil.move(str(topic), f"posted/{topic.name}")
    else:
        print("Preview only:", video)
