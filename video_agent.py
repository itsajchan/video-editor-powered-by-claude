#!/usr/bin/env python3
"""
Video Cleanup Agent — Built with the Claude Agent SDK

Takes an MP4 video file and produces a cleaned version with:
  - Echo/reverb reduction
  - Silent section removal
  - Filler word removal (um, uh, uhh, etc.)
  - A text transcript of the cleaned video

Usage:
    python main.py input_video.mp4
    python main.py input_video.mp4 --output cleaned_video.mp4

Requires:
    - Python 3.11+ (in venv)
    - pip install claude-agent-sdk openai-whisper deepfilternet torchaudio
    - ffmpeg installed (brew install ffmpeg)
    - ANTHROPIC_API_KEY environment variable set
"""

import asyncio
import sys
import os
from pathlib import Path
from datetime import datetime

from claude_agent_sdk import query, ClaudeAgentOptions
from claude_agent_sdk.types import (
    AssistantMessage,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
)


VIDEO_CLEANUP_PROMPT = """You are a video post-production engineer. Your job is to clean up
an MP4 video file by removing filler words, reducing echo/reverb, and trimming dead silence.

**Input video**: `{input_path}`
**Output video**: `{output_path}`
**Output transcript**: `{transcript_path}`
**Working directory**: `{work_dir}`

## Pipeline

Execute these steps IN ORDER. Use Bash for all ffmpeg and python commands.
The python environment at `{venv_python}` has `openai-whisper`, `torch`, `torchaudio`,
and `deepfilternet` installed.

### Step 1: Probe the input file

Run `ffprobe` on the input to get duration, resolution, codecs, and audio sample rate.
Store the duration and sample rate — you need them later.

### Step 2: Extract and clean audio with DeepFilterNet

DeepFilterNet is a deep-learning model that removes echo, reverb, and background noise
from speech. It works on the FULL audio file for best results (needs context).

a. Extract audio from the video as WAV (DeepFilterNet needs WAV input):
   `ffmpeg -y -i INPUT -vn -acodec pcm_s16le -ar 48000 -ac 1 {work_dir}/tmp/raw_audio.wav`

b. Run DeepFilterNet to clean the audio. Write and run this Python script:

```python
import warnings
warnings.filterwarnings("ignore")
from df.enhance import enhance, init_df, load_audio, save_audio

model, df_state, _ = init_df()
audio, _ = load_audio("{work_dir}/tmp/raw_audio.wav", sr=df_state.sr())
enhanced = enhance(model, df_state, audio)
save_audio("{work_dir}/tmp/cleaned_audio.wav", enhanced, sr=df_state.sr())
print("DeepFilterNet enhancement complete")
```

c. Apply additional ffmpeg audio polish on the DeepFilterNet output:
   `ffmpeg -y -i {work_dir}/tmp/cleaned_audio.wav -af "highpass=f=80,acompressor=threshold=-20dB:ratio=3:attack=5:release=50,loudnorm" {work_dir}/tmp/polished_audio.wav`

d. Mux the polished audio back onto the original video (keeps original video stream):
   `ffmpeg -y -i INPUT -i {work_dir}/tmp/polished_audio.wav -c:v copy -map 0:v:0 -map 1:a:0 {work_dir}/tmp/audio_cleaned.mp4`

### Step 3: Transcribe the CLEANED audio with Whisper

Transcribe the audio-cleaned video (not the original — this gives better accuracy).

```python
import whisper, json
model = whisper.load_model("medium")
result = model.transcribe("{work_dir}/tmp/audio_cleaned.mp4", word_timestamps=True)
segments = []
for seg in result["segments"]:
    for w in seg.get("words", []):
        segments.append({{"word": w["word"].strip(), "start": round(w["start"], 3), "end": round(w["end"], 3)}})
with open("{work_dir}/whisper_words.json", "w") as f:
    json.dump(segments, f, indent=2)
print(f"Transcribed {{len(segments)}} words")
print("Full text:", result["text"][:300], "...")
```

### Step 4: Identify segments to remove

Read `{work_dir}/whisper_words.json` and write a Python script that:

1. **Filler words**: Find words matching these patterns (case-insensitive, stripped of punctuation):
   - Exact matches: "um", "uh", "uhh", "umm", "erm", "hmm", "hm", "ah", "er", "ugh"
   - Mark each for removal. Add a small padding (0.05s before start, 0.05s after end) to
     catch the breath around the filler.

2. **Silent gaps**: Identify gaps between consecutive words where
   `next_word.start - prev_word.end > 0.7` seconds.
   Keep 0.3s of silence and trim the rest.

3. **Merge overlapping cuts**: Sort all cut segments by start time and merge any that overlap.

4. Write the final cut list to `{work_dir}/cut_segments.json` as:
   `[{{"start": float, "end": float, "reason": "filler|silence"}}]`

5. Print a summary: fillers found (list them), silence trimmed, total time to cut.

### Step 5: Build the final video

Using the cut segments from Step 4 and the audio-cleaned video from Step 2:

1. Compute KEEP segments: the inverse of the cut list over [0, duration].
   Filter out any keep segments shorter than 0.05s.

2. For each keep segment, extract a clip from the audio-cleaned video:
   `ffmpeg -y -i {work_dir}/tmp/audio_cleaned.mp4 -ss START -to END -c:v libx264 -preset fast -crf 23 -c:a aac -b:a 192k {work_dir}/tmp/clip_NNN.mp4`

   IMPORTANT: Use `-ss` BEFORE `-i` for fast seeking, but for frame accuracy put it after.
   Since we need accuracy here, put `-ss` after `-i`.

3. Create a concat list file (`{work_dir}/tmp/concat_list.txt`):
   ```
   file 'clip_000.mp4'
   file 'clip_001.mp4'
   ...
   ```

4. Concatenate all clips:
   `ffmpeg -y -f concat -safe 0 -i {work_dir}/tmp/concat_list.txt -c copy {output_path}`

5. Print before/after durations.

### Step 6: Generate the transcript

Read `{work_dir}/whisper_words.json` and `{work_dir}/cut_segments.json`.
Produce a clean transcript that:
- Excludes the filler words identified in Step 4
- Groups words into paragraphs (break after pauses > 1.5 seconds between words)
- Includes timestamps at the start of each paragraph like `[MM:SS]`
- Save to `{transcript_path}`

### Step 7: Cleanup temp files

Remove `{work_dir}/tmp/` entirely. Keep `whisper_words.json` and `cut_segments.json`
in `{work_dir}/` for reference.

Print a final summary:
- Original duration vs cleaned duration (and % reduction)
- Number of filler words removed (list the words)
- Seconds of silence trimmed
- Output file paths

## Important notes
- Create `{work_dir}/tmp/` at the start.
- Always use `-y` flag with ffmpeg to overwrite without prompting.
- Always check command exit codes. If something fails, read the error and fix it.
- Preserve original video quality — use CRF 23, fast preset for re-encoded segments.
- If the video has no audio track, skip audio processing and report that.
- DeepFilterNet may print warnings about torchaudio — those are safe to ignore.
"""


async def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <input_video.mp4> [--output <output_path.mp4>]")
        print("Example: python main.py recording.mp4")
        print("Example: python main.py recording.mp4 --output cleaned.mp4")
        sys.exit(1)

    input_path = os.path.abspath(sys.argv[1])
    if not os.path.exists(input_path):
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    # Parse optional --output flag
    output_path = None
    if "--output" in sys.argv:
        idx = sys.argv.index("--output")
        if idx + 1 < len(sys.argv):
            output_path = os.path.abspath(sys.argv[idx + 1])

    if output_path is None:
        stem = Path(input_path).stem
        outputs_dir = Path(os.path.dirname(os.path.abspath(__file__))) / "outputs" / stem
        outputs_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(outputs_dir / f"{stem}_cleaned.mp4")

    transcript_path = str(Path(output_path).with_suffix(".txt"))
    work_dir = os.path.dirname(output_path)
    venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "bin", "python")

    prompt = VIDEO_CLEANUP_PROMPT.format(
        input_path=input_path,
        output_path=output_path,
        transcript_path=transcript_path,
        work_dir=work_dir,
        venv_python=venv_python,
    )

    print(f"\n{'='*60}")
    print(f"  Video Cleanup Agent")
    print(f"  Input:      {input_path}")
    print(f"  Output:     {output_path}")
    print(f"  Transcript: {transcript_path}")
    print(f"  Started:    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    async for message in query(
        prompt=prompt,
        options=ClaudeAgentOptions(
            model="claude-sonnet-4-6",
            allowed_tools=[
                "Bash",         # Run ffmpeg, python, ffprobe commands
                "Read",         # Read intermediate JSON/text files
                "Write",        # Write helper scripts and transcript
            ],
            permission_mode="bypassPermissions",
            max_turns=50,
            max_budget_usd=50.00,
        ),
    ):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(block.text)
                elif isinstance(block, ToolUseBlock):
                    if block.name == "Bash":
                        cmd = block.input.get("command", "")
                        # Show a brief description of what's running
                        if "ffprobe" in cmd:
                            print("  -> Probing video file...")
                        elif "whisper" in cmd:
                            print("  -> Transcribing with Whisper...")
                        elif "ffmpeg" in cmd and "concat" in cmd:
                            print("  -> Concatenating clips...")
                        elif "ffmpeg" in cmd:
                            print("  -> Processing video with ffmpeg...")
                        elif "python" in cmd or venv_python in cmd:
                            print("  -> Running Python script...")
                        else:
                            print(f"  -> Running: {cmd[:80]}...")
                    elif block.name == "Write":
                        path = block.input.get("file_path", "")
                        print(f"  -> Writing: {os.path.basename(path)}")
                    elif block.name == "Read":
                        path = block.input.get("file_path", "")
                        print(f"  -> Reading: {os.path.basename(path)}")

        elif isinstance(message, ResultMessage):
            print(f"\n{'='*60}")
            print(f"  Video cleanup complete!")
            print(f"  Cost: ${message.total_cost_usd:.4f}")
            print(f"  Turns: {message.num_turns}")
            print(f"  Status: {message.subtype}")
            print(f"{'='*60}")

            if os.path.exists(output_path):
                size_mb = os.path.getsize(output_path) / (1024 * 1024)
                print(f"\n  Cleaned video: {output_path} ({size_mb:.1f} MB)")
            else:
                print(f"\n  Warning: Output video not found at {output_path}")

            if os.path.exists(transcript_path):
                print(f"  Transcript:    {transcript_path}")
            else:
                print(f"  Warning: Transcript not found at {transcript_path}")


if __name__ == "__main__":
    asyncio.run(main())
