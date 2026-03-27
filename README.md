# Video Cleanup Agent

An AI-powered video post-production tool built with the [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python). Feed it a rough MP4 and get back a polished video with clean audio and a text transcript.

## What It Does

Give this agent a video recording and it will:

1. **Remove echo and reverb** -- Uses [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), a deep learning speech enhancement model, to clean room acoustics from the entire audio track
2. **Remove filler words** -- Detects and cuts "um", "uh", "uhh", "hmm", "er", and similar filler words using [OpenAI Whisper](https://github.com/openai/whisper) word-level timestamps
3. **Trim dead silence** -- Finds gaps longer than 0.7s between words and trims them down to 0.3s of natural pause
4. **Produce a transcript** -- Generates a timestamped, paragraph-formatted text transcript with fillers removed

## How It Works

The script doesn't process video directly. It uses the Claude Agent SDK to spawn a Claude AI agent that **orchestrates** the entire pipeline:

```
video_agent.py
  --> Claude Agent SDK (spawns a Claude agent)
        --> Claude reads the prompt, decides what to do
              --> Bash: ffprobe (inspect video)
              --> Bash: ffmpeg (extract audio)
              --> Bash: python DeepFilterNet (clean echo/reverb)
              --> Bash: ffmpeg (polish audio + mux back)
              --> Bash: python Whisper (transcribe with timestamps)
              --> Bash: python (find fillers + silent gaps)
              --> Bash: ffmpeg (cut segments + concatenate)
              --> Write: save transcript
        --> Claude adapts if errors occur, retries, fixes issues
```

Claude acts as an intelligent automation layer -- it chains tools, reads intermediate outputs, handles edge cases, and recovers from errors. The heavy lifting is done by ffmpeg, Whisper, and DeepFilterNet.

### Processing Pipeline

```
Input MP4
   |
   v
[Step 1] ffprobe -- get duration, resolution, codecs
   |
   v
[Step 2] DeepFilterNet -- full-file echo/reverb/noise removal
   |        extract WAV --> enhance --> polish with ffmpeg --> mux back
   |
   v
[Step 3] Whisper -- transcribe CLEANED audio (better accuracy)
   |        produces word-level timestamps (whisper_words.json)
   |
   v
[Step 4] Analyze -- find filler words + silent gaps
   |        produces cut list (cut_segments.json)
   |
   v
[Step 5] ffmpeg -- cut unwanted segments, concatenate keeps
   |
   v
[Step 6] Transcript -- generate clean, timestamped text
   |
   v
Output: cleaned MP4 + transcript TXT
```

## Requirements

- **Python 3.11+**
- **ffmpeg** (with ffprobe)
- **Anthropic API key** with access to Claude Sonnet

### System Dependencies

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

## Setup

```bash
# Clone and enter the directory
cd video_analasys_claude_agent_sdk

# Create a Python 3.11 virtual environment
python3.11 -m venv venv
source venv/bin/activate

# Install Python dependencies
pip install claude-agent-sdk openai-whisper deepfilternet torchaudio

# Set your Anthropic API key
export ANTHROPIC_API_KEY="sk-ant-..."
```

> **Note on torch versions:** DeepFilterNet requires `torch==2.1.0` and `torchaudio==2.1.0` for compatibility. If you hit import errors, pin these versions:
> ```bash
> pip install torch==2.1.0 torchaudio==2.1.0
> ```

## Usage

### Basic

```bash
source venv/bin/activate
python video_agent.py recording.mp4
```

This produces:
- `recording_cleaned.mp4` -- the processed video
- `recording_cleaned.txt` -- the transcript

### Custom Output Path

```bash
python video_agent.py raw_footage.mp4 --output final_cut.mp4
```

This produces:
- `final_cut.mp4` -- the processed video
- `final_cut.txt` -- the transcript

### Examples

```bash
# Clean up a meeting recording
python video_agent.py ~/Videos/team_standup.mp4

# Clean a talk recording with custom output
python video_agent.py talk_raw.mp4 --output talk_final.mp4

# Process a file in another directory
python video_agent.py /path/to/interview.mp4 --output /path/to/output/interview_clean.mp4
```

## Output Files

| File | Description |
|------|-------------|
| `*_cleaned.mp4` | Video with clean audio, no fillers, no dead air |
| `*_cleaned.txt` | Timestamped transcript with paragraphs broken at natural pauses |
| `whisper_words.json` | Raw word-level timestamps from Whisper (kept for reference) |
| `cut_segments.json` | List of removed segments with reasons (kept for reference) |

### Transcript Format

```
[00:00] Welcome everyone to today's session. We're going to be talking about
the new API design and how it impacts our frontend architecture.

[00:15] The first thing I want to cover is the authentication flow. We made
some significant changes last sprint that I think are worth walking through.

[01:02] Let me share my screen and show you the actual code changes.
```

## Configuration

The agent's behavior is controlled by the prompt in `video_agent.py`. Key parameters you can tune:

| Parameter | Default | Location | Description |
|-----------|---------|----------|-------------|
| Whisper model | `base` | Prompt Step 3 | Options: `tiny`, `base`, `small`, `medium`, `large`. Larger = more accurate but slower |
| Silence threshold | `0.7s` | Prompt Step 4 | Gaps longer than this get trimmed |
| Silence keep | `0.3s` | Prompt Step 4 | How much pause to preserve after trimming |
| Video CRF | `23` | Prompt Step 5 | Quality (lower = better, 18-28 is typical) |
| Filler words | see list | Prompt Step 4 | Add/remove words from the detection list |
| Claude model | `claude-sonnet-4-6` | `ClaudeAgentOptions` | The AI model that orchestrates the pipeline |
| Budget limit | `$50.00` | `ClaudeAgentOptions` | Max API spend per run |
| Max turns | `50` | `ClaudeAgentOptions` | Max agent tool-use rounds |

## Cost

Each run costs roughly **$0.50 - $3.00** in Claude API usage depending on video length and how many retries the agent needs. The budget is capped at $50 as a safety limit. The agent prints the actual cost when it finishes:

```
============================================================
  Video cleanup complete!
  Cost: $1.2345
  Turns: 28
  Status: success
============================================================
```

## Troubleshooting

### "DeepFilterNet: No module named 'torchaudio.backend'"

Pin compatible versions:
```bash
pip install torch==2.1.0 torchaudio==2.1.0
```

### "ffmpeg: command not found"

Install ffmpeg:
```bash
brew install ffmpeg        # macOS
sudo apt install ffmpeg    # Ubuntu
```

### Whisper is slow

The default `base` model balances speed and accuracy. For faster processing, change the model in the prompt from `base` to `tiny`. For better accuracy (especially with accents), use `small` or `medium`.

### Agent runs out of turns

Increase `max_turns` in the `ClaudeAgentOptions` call. Long videos with many segments may need more than 50 turns.

### Output video has glitches at cut points

This can happen when cutting at non-keyframe boundaries. The agent uses `-c:v libx264` re-encoding for each segment to avoid this, but if you see issues, you can modify the prompt to use a lower CRF value (e.g., 18) for higher quality.

## How the Claude Agent SDK Works Here

The [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python) provides a Python interface to run Claude as an autonomous agent with tool access. In this project:

1. **`video_agent.py`** sends a detailed prompt describing the video cleanup pipeline
2. The SDK spawns a Claude agent with access to `Bash`, `Read`, and `Write` tools
3. Claude reads the prompt, then **autonomously** executes each step -- running shell commands, reading outputs, writing files
4. If a step fails (e.g., ffmpeg error), Claude reads the error message and adapts its approach
5. The script streams Claude's progress messages and tool calls to your terminal
6. When done, it reports the cost and output file locations

The `permission_mode="bypassPermissions"` setting lets the agent run commands without manual approval for each step. The `allowed_tools` list restricts what the agent can do to just the tools it needs.

## License

MIT
