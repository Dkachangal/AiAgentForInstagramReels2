import os
import re
import json
import time
import random
import asyncio
import subprocess
import urllib.parse
import xml.etree.ElementTree as ET
import requests
import edge_tts

# ==========================================
# 1. CONFIGURATION & SECRETS
# ==========================================
GEMINI_KEYS = [k.strip() for k in os.getenv("GEMINI_API_KEYS", "").split(",") if k.strip()]
PEXELS_KEYS = [k.strip() for k in os.getenv("PEXELS_API_KEYS", "").split(",") if k.strip()]

IG_USER_ID = os.getenv("IG_USER_ID", "").strip()
IG_ACCESS_TOKEN = os.getenv("IG_ACCESS_TOKEN", "").strip()
IG_API_VERSION = os.getenv("IG_API_VERSION", "v22.0").strip()
AUTO_PUBLISH_IG = os.getenv("AUTO_PUBLISH_IG", "true").lower() == "true"

HISTORY_FILE = "history.json"
VOICE = "en-US-AndrewNeural"  # Deep, engaging documentary voice


def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"topics": [], "media_ids": []}


def save_history(history):
    # Keep last 200 topics & 500 media IDs so prompt stays lean
    history["topics"] = history["topics"][-200:]
    history["media_ids"] = history["media_ids"][-500:]
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


# ==========================================
# 2. LIVE SPACE NEWS + GEMINI SCRIPTWRITER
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

    for key in keys:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.9,
                "responseMimeType": "application/json",
            },
        }
        try:
            res = requests.post(url, json=payload, timeout=30)
            if res.status_code == 200:
                data = res.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(text)
            else:
                print(f"[Gemini] Key failed ({res.status_code}), rotating...")
        except Exception as e:
            print(f"[Gemini] Error: {e}, rotating...")

    raise RuntimeError("All Gemini API keys exhausted or failed.")


def generate_viral_script(history):
    headlines = fetch_live_space_headlines()
    past_topics = ", ".join(history["topics"][-60:]) or "None yet"

    styles = [
        "Mind-blowing cosmic scale comparison",
        "Terrifying real space phenomenon",
        "Breaking astronomy discovery explained simply",
        "What would happen if you fell into / visited X",
        "Hidden mystery inside our own Solar System",
    ]
    chosen_style = random.choice(styles)

    prompt = f"""
You are a viral short-form space & astronomy documentary creator (like Astrum or Kurzgesagt).
Create ONE high-retention 25-second Instagram Reel script.

CREATIVE ANGLE FOR THIS VIDEO: {chosen_style}
RECENT SPACE HEADLINES FOR INSPIRATION (use one if exciting, or pick a timeless mind-blowing space topic):
{json.dumps(headlines[:10])}

STRICT ANTI-REPETITION RULE:
Do NOT cover any topic similar to these already-posted topics:
[{past_topics}]

RULES FOR VIRAL RETENTION:
1. Hook (0-3s): Start with an immediate pattern-interrupt question or shocking fact. Zero "Hey guys" or "Did you know".
2. Length: 55 to 70 words total (22-27 seconds spoken).
3. Structure: Break the script into EXACTLY 6 short visual scenes (each 1 sentence/clause, ~9-12 words).
4. Search Queries: For each scene, provide a 2-word visual search keyword that will match real NASA space footage or 4K astronomy video (e.g., "black hole", "jupiter storm", "iss earth", "nebula stars", "solar flare", "mars surface", "rocket launch", "astronaut spacewalk").
5. Caption: Write a curiosity-gap Instagram caption + 6 relevant space hashtags.

Return ONLY valid JSON matching this exact schema:
{{
  "topic_title": "Short unique topic name",
  "instagram_caption": "Engaging caption with a question to boost comments + hashtags",
  "scenes": [
    {{
      "narration": "Spoken line for scene 1",
      "search_query": "2-word NASA/space visual query"
    }}
  ]
}}
"""
    return call_gemini_with_rotation(prompt)


# ==========================================
# 3. REAL SPACE VISUALS (NASA + PEXELS)
# ==========================================
def fetch_nasa_video(query, used_ids):
    try:
        q = urllib.parse.quote(query)
        url = f"https://images-api.nasa.gov/search?q={q}&media_type=video"
        r = requests.get(url, timeout=15).json()
        items = r.get("collection", {}).get("items", [])
        random.shuffle(items)

        for item in items[:15]:
            nasa_id = item["data"][0]["nasa_id"]
            if nasa_id in used_ids:
                continue
            asset_url = f"https://images-api.nasa.gov/asset/{urllib.parse.quote(nasa_id)}"
            assets = requests.get(asset_url, timeout=15).json()
            hrefs = [a["href"] for a in assets.get("collection", {}).get("items", [])]

            # Prefer medium/orig mp4 (fast download, crisp HD, avoids huge 500MB raw files)
            mp4s = [h for h in hrefs if h.endswith(".mp4") and ("medium" in h or "mobile" in h or "orig" in h)]
            if mp4s:
                mp4s.sort(key=lambda x: 0 if "medium" in x else (1 if "orig" in x else 2))
                return mp4s[0], f"nasa_{nasa_id}"
    except Exception as e:
        print(f"[NASA API] Warning for '{query}': {e}")
    return None, None


def fetch_pexels_video(query, used_ids):
    if not PEXELS_KEYS:
        return None, None

    keys = PEXELS_KEYS.copy()
    random.shuffle(keys)

    for key in keys:
        try:
            url = f"https://api.pexels.com/videos/search?query={urllib.parse.quote(query + ' space')}&orientation=portrait&per_page=15"
            r = requests.get(url, headers={"Authorization": key}, timeout=15)
            if r.status_code != 200:
                continue
            videos = r.json().get("videos", [])
            random.shuffle(videos)
            for vid in videos:
                vid_id = f"pexels_{vid['id']}"
                if vid_id in used_ids:
                    continue
                # Pick HD vertical file (width >= 720)
                files = [f for f in vid.get("video_files", []) if f.get("file_type") == "video/mp4" and f.get("width", 0) >= 720]
                if files:
                    files.sort(key=lambda x: abs(x.get("width", 1080) - 1080))
                    return files[0]["link"], vid_id
        except Exception as e:
            print(f"[Pexels API] Warning: {e}")
    return None, None


def download_scene_clips(scenes, history):
    os.makedirs("temp_clips", exist_ok=True)
    clip_paths = []
    used_ids = set(history["media_ids"])

    for idx, scene in enumerate(scenes):
        query = scene["search_query"]
        print(f"[Visuals] Scene {idx+1}: Searching '{query}'...")

        # Alternate or prioritize real NASA footage first, fallback to Pexels portrait 4K
        video_url, media_id = fetch_nasa_video(query, used_ids)
        if not video_url:
            video_url, media_id = fetch_pexels_video(query, used_ids)
        if not video_url:
            video_url, media_id = fetch_pexels_video("galaxy nebula", used_ids)

        if not video_url:
            raise RuntimeError(f"Could not find any video clip for scene {idx+1}")

        raw_path = f"temp_clips/raw_{idx}.mp4"
        with requests.get(video_url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(raw_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

        used_ids.add(media_id)
        history["media_ids"].append(media_id)
        clip_paths.append(raw_path)

    return clip_paths


# ==========================================
# 5. VOICEOVER + WORD-LEVEL CAPTIONS
# ==========================================
async def generate_voice_and_subs(scenes):
    full_text = " ".join(s["narration"].strip() for s in scenes)
    audio_path = "voiceover.mp3"
    srt_path = "captions.srt"

    communicate = edge_tts.Communicate(full_text, VOICE, rate="+6%")
    submaker = edge_tts.SubMaker()

    with open(audio_path, "wb") as audio_file:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_file.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                submaker.feed(chunk)

    # Group words into punchy 3-word subtitle blocks for high Instagram retention
    raw_srt = submaker.get_srt()
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(format_punchy_srt(raw_srt, words_per_line=3))

    return audio_path, srt_path


def format_punchy_srt(raw_srt, words_per_line=3):
    blocks = [b.strip().split("\n") for b in raw_srt.strip().split("\n\n") if b.strip()]
    grouped = []
    idx = 1
    for i in range(0, len(blocks), words_per_line):
        chunk = blocks[i : i + words_per_line]
        if len(chunk[0]) < 3 or len(chunk[-1]) < 3:
            continue
        start_time = chunk[0][1].split(" --> ")[0]
        end_time = chunk[-1][1].split(" --> ")[1]
        phrase = " ".join(c[2].strip() for c in chunk).upper()
        # Clean punctuation clutter
        phrase = re.sub(r"[,;]", "", phrase)
        grouped.append(f"{idx}\n{start_time} --> {end_time}\n{phrase}\n")
        idx += 1
    return "\n".join(grouped)


def get_audio_duration(audio_path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path
    ]
    return float(subprocess.check_output(cmd).decode().strip())


# ==========================================
# 6. FFMPEG CINEMATIC VERTICAL ASSEMBLY
# ==========================================
def render_final_reel(clip_paths, audio_path, srt_path):
    total_duration = get_audio_duration(audio_path) + 0.6
    scene_duration = total_duration / len(clip_paths)
    normalized_clips = []

    for idx, raw_path in enumerate(clip_paths):
        norm_path = f"temp_clips/norm_{idx}.mp4"
        # Crop/scale any horizontal NASA or vertical Pexels video to crisp 1080x1920 30fps
        # Plus subtle zoom-in motion so static shots feel alive
        vf = (
            f"scale=1080:1920:force_original_aspect_ratio=increase,"
            f"crop=1080:1920,"
            f"zoompan=z='min(zoom+0.0008,1.12)':d={int(scene_duration*30)}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30,"
            f"eq=contrast=1.08:saturation=1.15"
        )
        cmd = [
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", raw_path,
            "-t", f"{scene_duration:.2f}",
            "-vf", vf,
            "-an", "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
            norm_path
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        normalized_clips.append(norm_path)

    with open("concat_list.txt", "w") as f:
        for p in normalized_clips:
            f.write(f"file '{p}'\n")

    concat_video = "temp_concat.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "concat_list.txt", "-c", "copy", concat_video],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

    final_output = "final_reel.mp4"
    subtitle_style = (
        "FontName=DejaVu Sans,FontSize=20,Bold=1,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,BackColour=&H80000000,BorderStyle=1,Outline=2.5,Shadow=1,"
        "Alignment=2,MarginV=95"
    )

    if os.path.exists("bg_music.mp3"):
        # Mix voiceover (100% volume) + ducked ambient space music (14% volume)
        cmd = [
            "ffmpeg", "-y",
            "-i", concat_video,
            "-i", audio_path,
            "-stream_loop", "-1", "-i", "bg_music.mp3",
            "-filter_complex",
            f"[0:v]subtitles={srt_path}:force_style='{subtitle_style}'[v];"
            f"[1:a]volume=1.15[vo];"
            f"[2:a]volume=0.14[bg];"
            f"[vo][bg]amix=inputs=2:duration=first:dropout_transition=2[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            "-t", f"{total_duration:.2f}",
            final_output
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", concat_video,
            "-i", audio_path,
            "-vf", f"subtitles={srt_path}:force_style='{subtitle_style}'",
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            "-t", f"{total_duration:.2f}",
            final_output
        ]

    subprocess.run(cmd, check=True)
    return final_output


# ==========================================
# 7. STAGE PUBLIC URL & UPLOAD TO INSTAGRAM
# ==========================================
def stage_video_public_url(video_path):
    # Uploads temporarily to Catbox (free, zero-account, direct MP4 link for Meta crawler)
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
    print(f"[Staging] Temporary public MP4 URL ready: {public_url}")
    return public_url


def publish_to_instagram(video_url, caption):
    base_url = f"https://graph.facebook.com/{IG_API_VERSION}/{IG_USER_ID}"

    # Step 1: Create Reels Container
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
    print(f"[Instagram] Container created: {container_id}. Waiting for processing...")

    # Step 2: Poll until Meta finishes downloading & encoding the Reel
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

    # Step 3: Publish Reel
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

    print("1. Discovering fresh space topic & writing script...")
    script_data = generate_viral_script(history)
    topic = script_data["topic_title"]
    caption = script_data["instagram_caption"]
    scenes = script_data["scenes"]
    print(f"   Selected Topic: {topic}")

    print("2. Fetching real NASA & 4K portrait space footage...")
    clip_paths = download_scene_clips(scenes, history)

    print("3. Generating neural voiceover & word-level captions...")
    audio_path, srt_path = asyncio.run(generate_voice_and_subs(scenes))

    print("4. Rendering final 1080x1920 vertical Reel...")
    final_video = render_final_reel(clip_paths, audio_path, srt_path)

    if AUTO_PUBLISH_IG:
        print("5. Uploading & publishing to Instagram...")
        public_url = stage_video_public_url(final_video)
        publish_to_instagram(public_url, caption)
    else:
        print("5. AUTO_PUBLISH_IG is false — skipping Instagram upload.")

    history["topics"].append(topic)
    save_history(history)
    print("Done! Memory updated.")


if __name__ == "__main__":
    main()