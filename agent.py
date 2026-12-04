import os
import re
import json
import time
import random
import asyncio
import subprocess
import urllib.parse
from datetime import datetime
import xml.etree.ElementTree as ET
import requests
import edge_tts

# ==========================================
# 1. CONFIGURATION & SECRETS
# ==========================================
GEMINI_KEYS = [k.strip() for k in os.getenv("GEMINI_API_KEYS", "").split(",") if k.strip()]
PIXABAY_KEYS = [k.strip() for k in os.getenv("PIXABAY_API_KEYS", "").split(",") if k.strip()]

IG_USER_ID = os.getenv("IG_USER_ID", "").strip()
IG_ACCESS_TOKEN = os.getenv("IG_ACCESS_TOKEN", "").strip()
IG_API_VERSION = os.getenv("IG_API_VERSION", "v22.0").strip()
AUTO_PUBLISH_IG = os.getenv("AUTO_PUBLISH_IG", "true").lower() == "true"

HISTORY_FILE = "history.json"
VOICE = "en-US-AndrewNeural"  # Deep, authoritative documentary voice


# ==========================================
# 2. SAFE MEMORY MANAGEMENT (HANDLES EMPTY JSON)
# ==========================================
def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                raw = f.read().strip()
                if raw:
                    data = json.loads(raw)
                    return {
                        "topics": data.get("topics", []),
                        "media_ids": data.get("media_ids", []),
                    }
        except Exception as e:
            print(f"[History] Empty or uninitialized history.json ({e}) — starting fresh.")
    return {"topics": [], "media_ids": []}


def save_history(history):
    history["topics"] = history["topics"][-250:]
    history["media_ids"] = history["media_ids"][-600:]
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


# ==========================================
# 3. LIVE SPACE NEWS + VIRAL GEMINI SCRIPTWRITER
# ==========================================
def fetch_live_space_headlines():
    feeds = [
        "https://www.nasa.gov/news-release/feed/",
        "https://www.space.com/feeds/all",
    ]
    headlines = []
    for url in feeds:
        try:
            r = requests.get(url, timeout=10)
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:8]:
                title = item.findtext("title")
                if title:
                    headlines.append(title.strip())
        except Exception:
            continue
    return headlines


def call_gemini_with_rotation(prompt):
    if not GEMINI_KEYS:
        raise RuntimeError("No GEMINI_API_KEYS provided in environment.")

    keys = GEMINI_KEYS.copy()
    random.shuffle(keys)
    models = ["gemini-2.5-flash", "gemini-2.0-flash"]

    for model in models:
        for key in keys:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.92,
                    "responseMimeType": "application/json",
                },
            }
            try:
                res = requests.post(url, json=payload, timeout=35)
                if res.status_code == 200:
                    data = res.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    return json.loads(text)
                print(f"[Gemini] {model} key failed ({res.status_code}), rotating...")
            except Exception as e:
                print(f"[Gemini] {model} error: {e}, rotating...")

    raise RuntimeError("All Gemini API keys and fallback models exhausted.")


def generate_viral_script(history):
    headlines = fetch_live_space_headlines()
    past_topics = ", ".join(history["topics"][-80:]) or "None yet"
    now = datetime.now()
    current_date = now.strftime("%B %d, %Y")
    current_year = now.strftime("%Y")

    viral_frameworks = [
        "Existential cosmic terror (real phenomena that could wipe out or swallow stars/planets)",
        "Mind-bending scale & time dilation (numbers so big the human brain breaks)",
        "Breaking astronomy discovery & what it actually means for humanity",
        "Extreme survival scenario (what happens second-by-second if you fell into X)",
        "Bizarre alien weather or impossible physics on a real exoplanet or moon",
        "Unexplained cosmic mystery that still baffles astrophysicists",
    ]
    chosen_angle = random.choice(viral_frameworks)

    prompt = f"""
You are the head writer for a viral short-form Space & Astrophysics Instagram Reels channel (millions of views per Reel, high share & save rate).
Today's Date: {current_date}

CREATIVE ANGLE FOR THIS REEL: {chosen_angle}
RECENT SPACE HEADLINES (use one if mind-blowing, or pick an unforgettable real cosmic phenomenon):
{json.dumps(headlines[:10])}

STRICT ANTI-REPETITION RULE:
NEVER repeat or closely overlap with any of these already-posted topics:
[{past_topics}]

VIRAL ENGINEERING RULES (FOLLOW STRICTLY):
1. THE 1.5-SECOND HOOK: Scene 1 MUST open with an immediate, visceral shock, contradiction, or high-stakes scenario. NEVER start with "Did you know", "In space", "Have you ever wondered", or "Today we're talking about".
2. PACING & LENGTH: Total script MUST be 58 to 72 words (23 to 27 seconds when spoken briskly). Short, punchy, cinematic sentences.
3. FAST VISUAL CUTS: Split the script into EXACTLY 7 micro-scenes (about 8-11 words per scene) so the visual changes every ~3.5 seconds to lock viewer retention.
4. CONCRETE VISUAL SEARCH QUERIES: For each scene, provide a 2-to-3-word concrete space visual query that retrieves REAL moving space footage/animations (e.g., "black hole", "solar flare", "nebula stars", "earth orbit", "jupiter storm", "mars surface", "supernova explosion", "astronaut spacewalk", "milky way", "rocket launch"). NEVER use abstract words like "gravity", "time", or "mystery" as search queries.
5. RE-WATCH LOOP ENDING: Make the final scene hit hard and flow naturally back into the opening hook.
6. VIRAL INSTAGRAM CAPTION & HASHTAGS:
   - Line 1: A bold, curiosity-gap hook sentence (no emojis overload, max 1-2 tasteful emojis).
   - Line 2: 1 short intriguing takeaway that makes people save/share the post.
   - Line 3: A specific, thought-provoking question that sparks debate in the comments.
   - Line 4: Exactly 8 high-performing, relevant hashtags tailored for {current_year} (mix broad reach like #space #astronomy #universe #cosmos with niche tags like #astrophysics #spacefacts #nasa #space{current_year}).

Return ONLY valid JSON matching this exact schema:
{{
  "topic_title": "Short unique topic name",
  "instagram_caption": "Line 1\\n\\nLine 2\\n\\nLine 3\\n\\n#space #astronomy ...",
  "scenes": [
    {{
      "narration": "Spoken line for scene 1",
      "search_query": "concrete space visual query"
    }}
  ]
}}
"""
    return call_gemini_with_rotation(prompt)


# ==========================================
# 4. REAL MOVING VIDEO FETCHER & VALIDATOR
# ==========================================
def get_video_info(video_path):
    """Validates that the file is a real playable video with duration > 3s (never a static image)."""
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_type,width,height:format=duration",
            "-of", "json",
            video_path,
        ]
        out = subprocess.check_output(cmd, timeout=15).decode().strip()
        info = json.loads(out)
        streams = info.get("streams", [])
        duration = float(info.get("format", {}).get("duration", 0))
        if streams and streams[0].get("codec_type") == "video" and duration >= 3.0:
            return True, duration
    except Exception:
        pass
    return False, 0.0


def fetch_nasa_video_candidates(query, used_ids):
    candidates = []
    try:
        q = urllib.parse.quote(query)
        url = f"https://images-api.nasa.gov/search?q={q}&media_type=video"
        r = requests.get(url, timeout=15).json()
        items = r.get("collection", {}).get("items", [])
        random.shuffle(items)

        for item in items[:15]:
            nasa_id = item["data"][0]["nasa_id"]
            full_id = f"nasa_{nasa_id}"
            if full_id in used_ids:
                continue
            asset_url = f"https://images-api.nasa.gov/asset/{urllib.parse.quote(nasa_id)}"
            assets = requests.get(asset_url, timeout=15).json()
            hrefs = [a["href"] for a in assets.get("collection", {}).get("items", [])]

            mp4s = [h for h in hrefs if h.endswith(".mp4") and ("medium" in h or "orig" in h or "mobile" in h)]
            if mp4s:
                mp4s.sort(key=lambda x: 0 if "medium" in x else (1 if "orig" in x else 2))
                candidates.append((mp4s[0], full_id))
                if len(candidates) >= 4:
                    break
    except Exception as e:
        print(f"[NASA API] Warning for '{query}': {e}")
    return candidates


def fetch_pixabay_video_candidates(query, used_ids):
    candidates = []
    if not PIXABAY_KEYS:
        return candidates

    keys = PIXABAY_KEYS.copy()
    random.shuffle(keys)

    for key in keys:
        try:
            q = urllib.parse.quote(f"{query} space")
            url = f"https://pixabay.com/api/videos/?key={key}&q={q}&video_type=all&per_page=15"
            r = requests.get(url, timeout=15)
            if r.status_code != 200:
                continue
            hits = r.json().get("hits", [])
            random.shuffle(hits)

            for hit in hits:
                vid_id = f"pixabay_{hit['id']}"
                if vid_id in used_ids or hit.get("duration", 0) < 4:
                    continue
                videos = hit.get("videos", {})
                for quality in ["large", "medium", "small"]:
                    v_info = videos.get(quality, {})
                    if v_info.get("url") and v_info.get("width", 0) >= 720:
                        candidates.append((v_info["url"], vid_id))
                        break
                if len(candidates) >= 4:
                    return candidates
        except Exception as e:
            print(f"[Pixabay API] Warning: {e}")
    return candidates


def try_download_valid_clip(candidates, raw_path, used_ids, history):
    for video_url, media_id in candidates:
        try:
            with requests.get(video_url, stream=True, timeout=45) as r:
                r.raise_for_status()
                with open(raw_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=16384):
                        f.write(chunk)

            is_valid, duration = get_video_info(raw_path)
            if is_valid:
                used_ids.add(media_id)
                history["media_ids"].append(media_id)
                return duration
            else:
                if os.path.exists(raw_path):
                    os.remove(raw_path)
        except Exception:
            if os.path.exists(raw_path):
                os.remove(raw_path)
            continue
    return 0.0


def download_scene_clips(scenes, history):
    os.makedirs("temp_clips", exist_ok=True)
    clip_records = []
    used_ids = set(history["media_ids"])
    fallback_queries = ["galaxy nebula", "earth from space", "solar flare", "stars cosmos", "black hole"]

    for idx, scene in enumerate(scenes):
        query = scene["search_query"]
        raw_path = f"temp_clips/raw_{idx}.mp4"
        print(f"[Visuals] Scene {idx+1}/{len(scenes)}: Searching real video for '{query}'...")

        # Alternate priority between NASA real space animations/footage and Pixabay 4K space visuals
        if idx % 2 == 0:
            sources = [
                fetch_nasa_video_candidates(query, used_ids),
                fetch_pixabay_video_candidates(query, used_ids),
            ]
        else:
            sources = [
                fetch_pixabay_video_candidates(query, used_ids),
                fetch_nasa_video_candidates(query, used_ids),
            ]

        duration = 0.0
        for candidates in sources:
            if candidates:
                duration = try_download_valid_clip(candidates, raw_path, used_ids, history)
                if duration > 0:
                    break

        # Guaranteed fallback search so every single scene gets a real moving video
        if duration == 0.0:
            fb_query = random.choice(fallback_queries)
            print(f"[Visuals] Fallback search for Scene {idx+1}: '{fb_query}'...")
            fb_candidates = fetch_pixabay_video_candidates(fb_query, used_ids) + fetch_nasa_video_candidates(fb_query, used_ids)
            duration = try_download_valid_clip(fb_candidates, raw_path, used_ids, history)

        if duration == 0.0:
            raise RuntimeError(f"Failed to download a valid moving video clip for scene {idx+1}")

        clip_records.append((raw_path, duration))

    return clip_records


# ==========================================
# 5. NEURAL VOICEOVER & SAFE WORD-BY-WORD CAPTIONS
# ==========================================
def format_srt_timestamp(seconds: float) -> str:
    millis = max(0, int(round(seconds * 1000)))
    hours = millis // 3_600_000
    millis %= 3_600_000
    minutes = millis // 60_000
    millis %= 60_000
    secs = millis // 1000
    ms = millis % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


async def generate_voice_and_subs(scenes):
    full_text = " ".join(s["narration"].strip() for s in scenes)
    audio_path = "voiceover.mp3"
    srt_path = "captions.srt"

    try:
        communicate = edge_tts.Communicate(full_text, VOICE, rate="+7%", boundary="WordBoundary")
    except TypeError:
        communicate = edge_tts.Communicate(full_text, VOICE, rate="+7%")

    word_events = []
    sentence_events = []

    with open(audio_path, "wb") as audio_file:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                audio_file.write(chunk["data"])
            elif ctype == "WordBoundary":
                start_s = chunk["offset"] / 10_000_000
                dur_s = chunk["duration"] / 10_000_000
                word_events.append((start_s, start_s + dur_s, chunk["text"].strip()))
            elif ctype == "SentenceBoundary":
                start_s = chunk["offset"] / 10_000_000
                dur_s = chunk["duration"] / 10_000_000
                sentence_events.append((start_s, start_s + dur_s, chunk["text"].strip()))

    # Fallback if an environment only emits SentenceBoundary events
    if not word_events and sentence_events:
        for s_start, s_end, s_text in sentence_events:
            words = s_text.split()
            if not words:
                continue
            step = (s_end - s_start) / len(words)
            for i, w in enumerate(words):
                word_events.append((s_start + i * step, s_start + (i + 1) * step, w))

    # Group into punchy 2-to-3 word captions for maximum Instagram retention
    grouped = []
    words_per_line = 3
    idx = 1
    for i in range(0, len(word_events), words_per_line):
        group = word_events[i : i + words_per_line]
        if not group:
            continue
        start_str = format_srt_timestamp(group[0][0])
        end_str = format_srt_timestamp(group[-1][1])
        phrase = " ".join(w[2] for w in group if w[2]).upper()
        phrase = re.sub(r"[,;]", "", phrase)
        if phrase:
            grouped.append(f"{idx}\n{start_str} --> {end_str}\n{phrase}\n")
            idx += 1

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(grouped))

    return audio_path, srt_path


def get_audio_duration(audio_path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path
    ]
    return float(subprocess.check_output(cmd).decode().strip())


# ==========================================
# 6. FFMPEG HIGH-QUALITY VERTICAL ASSEMBLY
# ==========================================
def render_final_reel(clip_records, audio_path, srt_path):
    total_duration = get_audio_duration(audio_path) + 0.5
    scene_duration = total_duration / len(clip_records)
    normalized_clips = []

    for idx, (raw_path, raw_dur) in enumerate(clip_records):
        norm_path = f"temp_clips/norm_{idx}.mp4"

        # Smart Midpoint Seek: skips NASA black screens / intro title cards on longer videos
        seek_start = 0.0
        if raw_dur > scene_duration + 6.0:
            max_seek = min(raw_dur - scene_duration - 1.0, 40.0)
            min_seek = min(3.5, max_seek * 0.4)
            if max_seek > min_seek:
                seek_start = round(random.uniform(min_seek, max_seek), 2)

        # Crisp 1080x1920 30fps center-crop + rich cosmic color grade
        vf = (
            "scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,"
            "fps=30,"
            "eq=contrast=1.08:saturation=1.18:brightness=0.01"
        )

        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{seek_start:.2f}",
            "-stream_loop", "-1",
            "-i", raw_path,
            "-t", f"{scene_duration:.2f}",
            "-vf", vf,
            "-an",
            "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
            norm_path,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        normalized_clips.append(norm_path)

    with open("concat_list.txt", "w", encoding="utf-8") as f:
        for p in normalized_clips:
            f.write(f"file '{p}'\n")

    concat_video = "temp_concat.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "concat_list.txt", "-c", "copy", concat_video],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

    final_output = "final_reel.mp4"
    # Positioned in the Reels safe zone (above IG caption/UI) with bold high-contrast outline
    subtitle_style = (
        "FontName=DejaVu Sans,FontSize=19,Bold=1,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,BorderStyle=1,Outline=3,Shadow=1.5,"
        "Alignment=2,MarginV=105"
    )

    if os.path.exists("bg_music.mp3"):
        # Voiceover boosted & crystal clear (1.35x); background music tucked softly at 7.5% (0.075)
        cmd = [
            "ffmpeg", "-y",
            "-i", concat_video,
            "-i", audio_path,
            "-stream_loop", "-1", "-i", "bg_music.mp3",
            "-filter_complex",
            f"[0:v]subtitles={srt_path}:force_style='{subtitle_style}'[v];"
            f"[1:a]aresample=44100,volume=1.35[vo];"
            f"[2:a]aresample=44100,volume=0.075[bg];"
            f"[vo][bg]amix=inputs=2:duration=first:dropout_transition=2[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            "-t", f"{total_duration:.2f}",
            final_output,
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", concat_video,
            "-i", audio_path,
            "-filter_complex",
            f"[0:v]subtitles={srt_path}:force_style='{subtitle_style}'[v];"
            f"[1:a]aresample=44100,volume=1.35[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            "-t", f"{total_duration:.2f}",
            final_output,
        ]

    subprocess.run(cmd, check=True)
    return final_output


# ==========================================
# 7. STAGE PUBLIC URL & PUBLISH TO INSTAGRAM
# ==========================================
def stage_video_public_url(video_path):
    with open(video_path, "rb") as f:
        res = requests.post(
            "https://catbox.moe/user/api.php",
            data={"reqtype": "fileupload"},
            files={"fileToUpload": ("reel.mp4", f, "video/mp4")},
            timeout=90,
        )
    res.raise_for_status()
    public_url = res.text.strip()
    if not public_url.startswith("https://"):
        raise RuntimeError(f"Failed to stage public video URL: {public_url}")
    print(f"[Staging] Public MP4 URL ready: {public_url}")
    return public_url


def publish_to_instagram(video_url, caption):
    base_url = f"https://graph.facebook.com/{IG_API_VERSION}/{IG_USER_ID}"

    create_res = requests.post(
        f"{base_url}/media",
        data={
            "media_type": "REELS",
            "video_url": video_url,
            "caption": caption,
            "share_to_feed": "true",
            "access_token": IG_ACCESS_TOKEN,
        },
        timeout=30,
    ).json()

    if "id" not in create_res:
        raise RuntimeError(f"Instagram container creation failed: {create_res}")

    container_id = create_res["id"]
    print(f"[Instagram] Container created: {container_id}. Waiting for Meta processing...")

    for _ in range(24):
        time.sleep(10)
        status_res = requests.get(
            f"https://graph.facebook.com/{IG_API_VERSION}/{container_id}",
            params={"fields": "status_code,status", "access_token": IG_ACCESS_TOKEN},
            timeout=15,
        ).json()
        code = status_res.get("status_code")
        print(f"[Instagram] Status: {code}")
        if code == "FINISHED":
            break
        if code == "ERROR":
            raise RuntimeError(f"Instagram processing error: {status_res}")
    else:
        raise TimeoutError("Timed out waiting for Instagram to process the Reel.")

    pub_res = requests.post(
        f"{base_url}/media_publish",
        data={"creation_id": container_id, "access_token": IG_ACCESS_TOKEN},
        timeout=30,
    ).json()

    if "id" not in pub_res:
        raise RuntimeError(f"Instagram publish failed: {pub_res}")

    print(f"[Instagram] SUCCESS! Published Reel ID: {pub_res['id']}")


# ==========================================
# MAIN PIPELINE
# ==========================================
def main():
    history = load_history()

    print("1. Discovering fresh space topic & writing viral script...")
    script_data = generate_viral_script(history)
    topic = script_data["topic_title"]
    caption = script_data["instagram_caption"]
    scenes = script_data["scenes"]
    print(f"   Selected Topic: {topic}")

    print("2. Fetching & validating 7 real moving space videos (NASA + Pixabay)...")
    clip_records = download_scene_clips(scenes, history)

    print("3. Generating neural voiceover & word-level captions...")
    audio_path, srt_path = asyncio.run(generate_voice_and_subs(scenes))

    print("4. Rendering final 1080x1920 vertical Reel...")
    final_video = render_final_reel(clip_records, audio_path, srt_path)

    if AUTO_PUBLISH_IG:
        print("5. Uploading & publishing to Instagram...")
        public_url = stage_video_public_url(final_video)
        publish_to_instagram(public_url, caption)
    else:
        print("5. AUTO_PUBLISH_IG is false — skipping Instagram upload.")

    history["topics"].append(topic)
    save_history(history)
    print("Done! Memory saved to history.json.")


if __name__ == "__main__":
    main()