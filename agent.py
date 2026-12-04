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
HTTPS = "https:" + "//"  # Prevents browsers/editors from auto-converting URLs into Markdown links

GEMINI_KEYS = [k.strip() for k in os.getenv("GEMINI_API_KEYS", "").split(",") if k.strip()]
PIXABAY_KEYS = [k.strip() for k in os.getenv("PIXABAY_API_KEYS", "").split(",") if k.strip()]

IG_USER_ID = os.getenv("IG_USER_ID", "").strip()
IG_ACCESS_TOKEN = os.getenv("IG_ACCESS_TOKEN", "").strip()
IG_API_VERSION = os.getenv("IG_API_VERSION", "v22.0").strip()
AUTO_PUBLISH_IG = os.getenv("AUTO_PUBLISH_IG", "true").lower() == "true"

HISTORY_FILE = "history.json"
VOICE = "en-US-AndrewNeural"  # Deep, authoritative documentary voice

# Priority model list: tries your exact models first, locks onto the first working combo
GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite-preview",
    "gemini-2.5-flash",
]

LOCKED_COMBO = None  # Tuple of (model, key, endpoint_type)
FAILED_COMBOS = set()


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
                        "core_subjects": data.get("core_subjects", []),
                        "media_ids": data.get("media_ids", []),
                    }
        except Exception as e:
            print(f"[History] Empty or uninitialized history.json ({e}) — starting fresh.")
    return {"topics": [], "core_subjects": [], "media_ids": []}


def save_history(history):
    history["topics"] = history["topics"][-400:]
    history["core_subjects"] = history["core_subjects"][-400:]
    history["media_ids"] = history["media_ids"][-800:]
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


# ==========================================
# 3. LIVE SPACE FEEDS + LOCKED GEMINI ENGINE
# ==========================================
def fetch_live_space_headlines():
    feeds = [
        f"{HTTPS}www.nasa.gov/news-release/feed/",
        f"{HTTPS}www.space.com/feeds/all",
        f"{HTTPS}www.universetoday.com/feed/",
        f"{HTTPS}phys.org/rss-feed/space-news/",
    ]
    headlines = []
    for url in feeds:
        try:
            r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:6]:
                title = item.findtext("title")
                if title:
                    headlines.append(title.strip())
        except Exception:
            continue
    random.shuffle(headlines)
    return headlines[:14]


def _extract_json_from_text(text):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _send_gemini_request(model, key, endpoint_type, prompt, temperature=0.95):
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }

    if endpoint_type == "ai_studio":
        url = f"{HTTPS}[generativelanguage.googleapis.com/v1beta/models/](https://generativelanguage.googleapis.com/v1beta/models/){model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        }
        res = requests.post(url, headers=headers, json=payload, timeout=35)
    else:
        url = f"{HTTPS}[aiplatform.googleapis.com/v1/publishers/google/models/](https://aiplatform.googleapis.com/v1/publishers/google/models/){model}:generateContent"
        headers = {"Content-Type": "application/json"}
        res = requests.post(url, headers=headers, params={"key": key}, json=payload, timeout=35)

    if res.status_code != 200:
        raise RuntimeError(f"HTTP {res.status_code}: {res.text[:160]}")

    data = res.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return _extract_json_from_text(text)


def call_gemini_locked(prompt, temperature=0.95):
    global LOCKED_COMBO

    if not GEMINI_KEYS:
        raise RuntimeError("No GEMINI_API_KEYS provided in environment.")

    # 1. Reuse the locked (model, key, endpoint) if already verified in this run
    if LOCKED_COMBO is not None:
        model, key, endpoint_type = LOCKED_COMBO
        try:
            return _send_gemini_request(model, key, endpoint_type, prompt, temperature)
        except Exception as e:
            safe_err = str(e).split("?key=")[0]
            print(f"[Gemini] Locked {model} ({endpoint_type}) hit error ({safe_err}), unlocking & failing over...")
            FAILED_COMBOS.add(LOCKED_COMBO)
            LOCKED_COMBO = None

    # 2. Prioritize ai_studio first across rotated keys; lock the first working combo
    shuffled_keys = GEMINI_KEYS.copy()
    random.shuffle(shuffled_keys)

    for model in GEMINI_MODELS:
        for key in shuffled_keys:
            for endpoint_type in ["ai_studio", "vertex_express"]:
                combo = (model, key, endpoint_type)
                if combo in FAILED_COMBOS:
                    continue
                try:
                    result = _send_gemini_request(model, key, endpoint_type, prompt, temperature)
                    LOCKED_COMBO = combo
                    print(f"[Gemini] LOCKED active model for this run: {model} via {endpoint_type}")
                    return result
                except Exception as e:
                    FAILED_COMBOS.add(combo)
                    safe_err = str(e).split("?key=")[0]
                    print(f"[Gemini] {model} ({endpoint_type}) failed ({safe_err}) — trying next...")

    raise RuntimeError("All configured Gemini models and API keys failed.")


def generate_viral_script(history):
    headlines = fetch_live_space_headlines()
    past_topics = ", ".join(history["topics"][-120:]) or "None yet"
    past_subjects = ", ".join(history["core_subjects"][-150:]) or "None yet"

    now = datetime.now()
    current_date = now.strftime("%B %d, %Y")
    current_year = now.strftime("%Y")

    viral_archetypes = [
        "Cosmic Horror & Existential Scale (real phenomena that silently destroy stars, bend reality, or dwarf everything humans comprehend)",
        "Forbidden Physics & Extreme Worlds (real exoplanets or moons with glass rain, molten iron storms, or oceans deeper than Earth is wide)",
        "Time Dilation & Relativity Mind-Benders (how gravity, black holes, or near-light-speed travel breaks time itself)",
        "Latest Space Discovery Decoded (taking a cutting-edge astronomy finding and revealing the shocking implication nobody is talking about)",
        "Second-by-Second Cosmic Survival (what would physically happen to your body if you stepped onto a neutron star, rogue planet, or gas giant core)",
        "Unsolved Deep-Space Anomalies (real signals, missing stars, massive voids, or cosmic structures that defy current astrophysics)",
    ]
    chosen_archetype = random.choice(viral_archetypes)

    # Step 1A: Brainstorm 3 out-of-the-box viral concepts & pick the strongest one
    scout_prompt = f"""
You are a viral Instagram Reels strategist for a top Space & Astrophysics channel.
Today's Date: {current_date}
Target Archetype: {chosen_archetype}

LIVE ASTRONOMY NEWS HEADLINES TODAY:
{json.dumps(headlines)}

ALREADY COVERED TOPICS (STRICTLY FORBIDDEN — DO NOT REPEAT OR PARAPHRASE):
Topics: [{past_topics}]
Core Subjects: [{past_subjects}]

TASK:
Brainstorm 3 completely different, out-of-the-box, jaw-dropping space/astronomy Reel concepts that people on Instagram in {current_year} immediately share to their Stories or send to friends.
Avoid overdone beginner cliches (like basic "Sun is big" or generic "Black holes suck things in") unless there is a bizarre, little-known twist or breaking discovery.
Select the SINGLE strongest concept with the highest viral hook, awe factor, and visual potential.

Return ONLY valid JSON:
{{
  "selected_topic_title": "Catchy, specific title of the winning concept",
  "core_subject_slug": "lowercase-hyphenated-subject-id (e.g. bootes-void-silence or wasp-76b-iron-rain)",
  "viral_angle": "Why this blows the viewer's mind in 1 sentence",
  "opening_hook": "A brutal, scroll-stopping 1.5-second opening line (NO 'Did you know' or 'In space')"
}}
"""
    concept = call_gemini_locked(scout_prompt, temperature=0.98)
    print(f"   [Scout] Winning Concept: {concept['selected_topic_title']} ({concept['core_subject_slug']})")

    # Step 1B: Write a tight 20-24 second retention-engineered script + 7 visual cuts
    director_prompt = f"""
You are an elite short-form documentary scriptwriter (think Astrum meets high-retention Instagram Reels).
Today's Date: {current_date}

APPROVED CONCEPT:
- Topic: {concept['selected_topic_title']}
- Core Subject: {concept['core_subject_slug']}
- Viral Angle: {concept['viral_angle']}
- Opening Hook: {concept['opening_hook']}

STRICT RETENTION & PACING RULES:
1. EXACT DURATION TARGET (20 TO 24 SECONDS): Write 54 to 64 words TOTAL across all scenes. Every single word must earn its place. No filler, no slow intros, no "follow for more".
2. THE 1.5-SECOND HOOK: Start Scene 1 with the shocking hook immediately.
3. 7 RAPID VISUAL SCENES: Split the script into EXACTLY 7 micro-scenes (7 to 10 words per scene) so the video cuts every ~3.1 seconds to lock viewer attention.
4. CONCRETE MOVING-VIDEO QUERIES: For each scene, provide a 2-to-3-word concrete space visual query that matches real NASA animations/footage or HD cosmos videos (e.g., "black hole", "solar flare", "nebula stars", "earth orbit", "jupiter storm", "supernova explosion", "neutron star", "milky way", "astronaut spacewalk", "exoplanet orbit"). NEVER use abstract words like "time", "silence", or "gravity".
5. SEAMLESS LOOP ENDING: Scene 7 must end on a chilling or awe-inspiring punchline that naturally loops back into Scene 1 (maximizing replays).
6. VIRAL {current_year} INSTAGRAM CAPTION:
   - Line 1: A bold curiosity-gap hook (max 1-2 tasteful emojis).
   - Line 2: 1 concise mind-blowing takeaway that makes viewers hit Save.
   - Line 3: A specific, debate-sparking question to drive comments.
   - Line 4: Exactly 8 high-reach + niche space hashtags for {current_year}.

Return ONLY valid JSON:
{{
  "topic_title": {json.dumps(concept['selected_topic_title'])},
  "core_subject_slug": {json.dumps(concept['core_subject_slug'])},
  "instagram_caption": "Line 1\\n\\nLine 2\\n\\nLine 3\\n\\n#space #astronomy ...",
  "scenes": [
    {{
      "narration": "Spoken line for scene 1",
      "search_query": "concrete space visual query"
    }}
  ]
}}
"""
    return call_gemini_locked(director_prompt, temperature=0.88)


# ==========================================
# 4. REAL MOVING VIDEO FETCHER & VALIDATOR
# ==========================================
def get_video_info(video_path):
    """Validates that the downloaded file is a real moving video with duration >= 3.0s."""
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
        nasa_base = f"{HTTPS}images-api.nasa.gov"
        url = f"{nasa_base}/search?q={q}&media_type=video"
        r = requests.get(url, timeout=15).json()
        items = r.get("collection", {}).get("items", [])
        random.shuffle(items)

        for item in items[:15]:
            nasa_id = item["data"][0]["nasa_id"]
            full_id = f"nasa_{nasa_id}"
            if full_id in used_ids:
                continue
            asset_url = f"{nasa_base}/asset/{urllib.parse.quote(nasa_id)}"
            assets = requests.get(asset_url, timeout=15).json()
            hrefs = [a["href"] for a in assets.get("collection", {}).get("items", [])]

            # Prefer medium/mobile MP4s (fast 720p/1080p download, avoids massive 500MB files)
            mp4s = [h for h in hrefs if h.endswith(".mp4") and ("medium" in h or "mobile" in h or "orig" in h)]
            if mp4s:
                mp4s.sort(key=lambda x: 0 if "medium" in x else (1 if "mobile" in x else 2))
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
    pixabay_base = f"{HTTPS}[pixabay.com/api/videos/](https://pixabay.com/api/videos/)"

    for key in keys:
        try:
            q = urllib.parse.quote(f"{query} space")
            url = f"{pixabay_base}?key={key}&q={q}&video_type=all&per_page=15"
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
                # Prefer medium (720p/1080p fast download) before large (4K)
                for quality in ["medium", "large", "small"]:
                    v_info = videos.get(quality, {})
                    if v_info.get("url") and v_info.get("width", 0) >= 640:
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
        query = scene.get("search_query", "nebula stars")
        raw_path = f"temp_clips/raw_{idx}.mp4"
        print(f"[Visuals] Scene {idx+1}/{len(scenes)}: Searching moving video for '{query}'...")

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


def get_audio_duration(audio_path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path
    ]
    return float(subprocess.check_output(cmd).decode().strip())


async def generate_voice_and_subs(scenes):
    full_text = " ".join(s.get("narration", "").strip() for s in scenes)
    audio_path = "voiceover.mp3"
    srt_path = "captions.srt"

    try:
        communicate = edge_tts.Communicate(full_text, VOICE, rate="+8%", boundary="WordBoundary")
    except TypeError:
        communicate = edge_tts.Communicate(full_text, VOICE, rate="+8%")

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

    if not word_events and sentence_events:
        for s_start, s_end, s_text in sentence_events:
            words = s_text.split()
            if not words:
                continue
            step = (s_end - s_start) / len(words)
            for i, w in enumerate(words):
                word_events.append((s_start + i * step, s_start + (i + 1) * step, w))

    if not word_events:
        total_audio_dur = get_audio_duration(audio_path)
        words = full_text.split()
        step = total_audio_dur / max(1, len(words))
        for i, w in enumerate(words):
            word_events.append((i * step, (i + 1) * step, w))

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


# ==========================================
# 6. FAST 720P VERTICAL ASSEMBLY (720x1280)
# ==========================================
def render_final_reel(clip_records, audio_path, srt_path):
    total_duration = get_audio_duration(audio_path) + 0.45
    scene_duration = total_duration / len(clip_records)
    normalized_clips = []

    for idx, (raw_path, raw_dur) in enumerate(clip_records):
        norm_path = f"temp_clips/norm_{idx}.mp4"

        # Smart Midpoint Seek: skips NASA black screens / intro slates on longer clips
        seek_start = 0.0
        if raw_dur > scene_duration + 6.0:
            max_seek = min(raw_dur - scene_duration - 1.0, 40.0)
            min_seek = min(3.5, max_seek * 0.4)
            if max_seek > min_seek:
                seek_start = round(random.uniform(min_seek, max_seek), 2)

        # Crisp 720x1280 30fps vertical HD — renders 2x faster & uploads 3x faster
        vf = (
            "scale=720:1280:force_original_aspect_ratio=increase,"
            "crop=720:1280,"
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
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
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
    subtitle_style = (
        "FontName=DejaVu Sans,FontSize=18,Bold=1,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,BorderStyle=1,Outline=2.5,Shadow=1.2,"
        "Alignment=2,MarginV=85"
    )

    if os.path.exists("bg_music.mp3"):
        # Voiceover crystal clear (1.40x); background music tucked gently at 6.5% (0.065)
        cmd = [
            "ffmpeg", "-y",
            "-i", concat_video,
            "-i", audio_path,
            "-stream_loop", "-1", "-i", "bg_music.mp3",
            "-filter_complex",
            f"[0:v]subtitles={srt_path}:force_style='{subtitle_style}'[v];"
            f"[1:a]aresample=44100,volume=1.40[vo];"
            f"[2:a]aresample=44100,volume=0.065[bg];"
            f"[vo][bg]amix=inputs=2:duration=first:dropout_transition=2[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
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
            f"[1:a]aresample=44100,volume=1.40[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            "-t", f"{total_duration:.2f}",
            final_output,
        ]

    subprocess.run(cmd, check=True)
    size_mb = os.path.getsize(final_output) / (1024 * 1024)
    print(f"   Rendered {final_output} ({size_mb:.2f} MB)")
    return final_output


# ==========================================
# 7. DIRECT META UPLOAD + FALLBACK STAGING
# ==========================================
def stage_video_public_url(video_path):
    headers = {"User-Agent": "SpaceReelsAgent/1.0"}

    # 1. Litterbox (24h direct MP4 hosting)
    try:
        litterbox_url = f"{HTTPS}litterbox.catbox.moe/resources/internals/api.php"
        with open(video_path, "rb") as f:
            res = requests.post(
                litterbox_url,
                headers=headers,
                data={"reqtype": "fileupload", "time": "24h"},
                files={"fileToUpload": ("reel.mp4", f, "video/mp4")},
                timeout=90,
            )
        res.raise_for_status()
        public_url = res.text.strip()
        if public_url.startswith(HTTPS):
            print(f"[Staging] Public MP4 URL ready (Litterbox): {public_url}")
            return public_url
    except Exception as e:
        print(f"[Staging] Litterbox failed ({e}), trying 0x0.st...")

    # 2. 0x0.st direct link
    try:
        with open(video_path, "rb") as f:
            res = requests.post(
                f"{HTTPS}0x0.st",
                headers=headers,
                files={"file": ("reel.mp4", f, "video/mp4")},
                timeout=90,
            )
        res.raise_for_status()
        public_url = res.text.strip()
        if public_url.startswith(HTTPS):
            print(f"[Staging] Public MP4 URL ready (0x0.st): {public_url}")
            return public_url
    except Exception as e:
        print(f"[Staging] 0x0.st failed ({e}), trying tmpfiles.org...")

    # 3. tmpfiles.org direct link
    tmpfiles_url = f"{HTTPS}tmpfiles.org/api/v1/upload"
    with open(video_path, "rb") as f:
        res = requests.post(
            tmpfiles_url,
            headers=headers,
            files={"file": ("reel.mp4", f, "video/mp4")},
            timeout=90,
        )
    res.raise_for_status()
    raw_url = res.json()["data"]["url"].strip()
    public_url = raw_url.replace(f"{HTTPS}tmpfiles.org/", f"{HTTPS}tmpfiles.org/dl/")
    print(f"[Staging] Public MP4 URL ready (tmpfiles): {public_url}")
    return public_url


def publish_to_instagram(video_path, caption):
    graph_root = f"{HTTPS}graph.facebook.com"
    base_url = f"{graph_root}/{IG_API_VERSION}/{IG_USER_ID}"
    container_id = None

    # Primary Method: Direct Resumable Binary Upload to Meta (no external host bottlenecks)
    try:
        print("[Instagram] Initializing direct resumable upload to Meta...")
        init_res = requests.post(
            f"{base_url}/media",
            data={
                "media_type": "REELS",
                "upload_type": "resumable",
                "caption": caption,
                "share_to_feed": "true",
                "access_token": IG_ACCESS_TOKEN,
            },
            timeout=30,
        ).json()

        if "id" in init_res and "uri" in init_res:
            container_id = init_res["id"]
            upload_uri = init_res["uri"]
            file_size = os.path.getsize(video_path)
            print(f"[Instagram] Uploading {file_size} bytes directly to Meta container {container_id}...")

            with open(video_path, "rb") as f:
                up_res = requests.post(
                    upload_uri,
                    headers={
                        "Authorization": f"OAuth {IG_ACCESS_TOKEN}",
                        "offset": "0",
                        "file_size": str(file_size),
                        "Content-Type": "application/octet-stream",
                    },
                    data=f,
                    timeout=120,
                )
            up_res.raise_for_status()
            print(f"[Instagram] Direct binary upload complete: {up_res.text[:120]}")
        else:
            print(f"[Instagram] Resumable init unavailable ({init_res}), falling back to public URL...")
    except Exception as e:
        print(f"[Instagram] Direct upload failed ({e}), falling back to public URL...")
        container_id = None

    # Fallback Method: Stage on public host & pass video_url
    if not container_id:
        public_url = stage_video_public_url(video_path)
        create_res = requests.post(
            f"{base_url}/media",
            data={
                "media_type": "REELS",
                "video_url": public_url,
                "caption": caption,
                "share_to_feed": "true",
                "access_token": IG_ACCESS_TOKEN,
            },
            timeout=30,
        ).json()

        if "id" not in create_res:
            raise RuntimeError(f"Instagram container creation failed: {create_res}")
        container_id = create_res["id"]

    print(f"[Instagram] Container {container_id} ready. Waiting for Meta encoding...")

    for attempt in range(45):
        time.sleep(10)
        status_res = requests.get(
            f"{graph_root}/{IG_API_VERSION}/{container_id}",
            params={"fields": "status_code,status", "access_token": IG_ACCESS_TOKEN},
            timeout=20,
        ).json()
        code = status_res.get("status_code")
        print(f"[Instagram] Poll {attempt + 1}/45 — Status: {code} ({status_res.get('status', '')})")
        if code == "FINISHED":
            break
        if code == "ERROR":
            raise RuntimeError(f"Instagram processing error: {status_res}")
    else:
        raise TimeoutError("Timed out waiting for Instagram to process the Reel after 450s.")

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

    print("1. Scouting trending space angles & engineering viral 22s script...")
    script_data = generate_viral_script(history)
    topic = script_data["topic_title"]
    core_slug = script_data.get("core_subject_slug", topic.lower().replace(" ", "-"))
    caption = script_data["instagram_caption"]
    scenes = script_data["scenes"]
    print(f"   Selected Topic: {topic}")

    print(f"2. Fetching & validating {len(scenes)} real moving space videos (NASA + Pixabay)...")
    clip_records = download_scene_clips(scenes, history)

    print("3. Generating neural voiceover & word-level captions...")
    audio_path, srt_path = asyncio.run(generate_voice_and_subs(scenes))

    print("4. Rendering final 720x1280 vertical HD Reel...")
    final_video = render_final_reel(clip_records, audio_path, srt_path)

    if AUTO_PUBLISH_IG:
        print("5. Uploading & publishing directly to Instagram...")
        publish_to_instagram(final_video, caption)
    else:
        print("5. AUTO_PUBLISH_IG is false — skipping Instagram upload.")

    history["topics"].append(topic)
    history["core_subjects"].append(core_slug)
    save_history(history)
    print("Done! Memory saved to history.json.")


if __name__ == "__main__":
    main()