"""Generate natural Chinese child-voice PCM WAV prompts for cat_collector.

Usage:
    uv run --no-project --with edge-tts --with av python scripts/generate_collector_voice.py \
        --output data/collector/voice --voice zh-CN-YunxiaNeural --rate +8%
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
from pathlib import Path
import struct
import wave

import av
import edge_tts

DEFAULT_VOICE = "zh-CN-YunxiaNeural"
DEFAULT_RATE = "+8%"
SAMPLE_RATE = 24000

# Active phrases used by automatic.py / runtime.py (plus legacy fallbacks).
FIXED_PHRASES: list[str] = [
    # Active automatic / paper-capture mode
    "正在拍摄，请保持作业本平稳。",
    "可以取书或翻页。",
    "原图已保存，正在检查分页，请稍候。",
    "原图已保存，可以翻页或换下一本。",
    "本页已保存并进入提交队列，可以取书或翻页。",
    "原图已保存，分页未完成，尚未提交，请教师处理。",
    "原图已保存，后续处理失败，尚未提交，请教师处理。",
    "刚才未拍好，请重新放好作业本。",
    "拍摄暂停，请联系教师。",
    "本开页已录好，可以翻页；完成后请点击完成本次录页。",
    "请放书。",
    # Legacy / manual fallback phrases kept for compatibility
    "请放好作业本，保持平稳。",
    "拍好了，继续请直接翻页，完成请取走作业本。",
    "正在拍。",
    "下一位，请选择姓名。",
    "刚才未拍好，请重新选名再拍。",
    "请先选择自己的姓名。",
]


def load_all_phrases(wait_prompts_path: Path) -> list[str]:
    wait_phrases = json.loads(wait_prompts_path.read_text(encoding="utf-8"))
    seen: set[str] = set()
    ordered: list[str] = []
    for phrase in [*FIXED_PHRASES, *wait_phrases]:
        if phrase not in seen:
            seen.add(phrase)
            ordered.append(phrase)
    return ordered


def trim_silence_pcm16(pcm: bytes, sample_rate: int = SAMPLE_RATE, threshold: int = 260, pad_ms: int = 40) -> bytes:
    n_samples = len(pcm) // 2
    if n_samples == 0:
        return pcm
    samples = struct.unpack(f"<{n_samples}h", pcm)
    first = 0
    while first < n_samples and abs(samples[first]) < threshold:
        first += 1
    last = n_samples - 1
    while last > first and abs(samples[last]) < threshold:
        last -= 1
    if first >= last:
        return pcm
    pad = int(sample_rate * pad_ms / 1000)
    start = max(0, first - pad)
    end = min(n_samples, last + pad + 1)
    return pcm[start * 2 : end * 2]


async def synthesize_pcm(text: str, voice: str, rate: str, pitch: str) -> bytes:
    comm = edge_tts.Communicate(text, voice=voice, rate=rate, pitch=pitch)
    buf = io.BytesIO()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    buf.seek(0)
    container = av.open(buf, format="mp3")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    pcm = bytearray()
    for frame in container.decode(audio=0):
        for rframe in resampler.resample(frame):
            pcm.extend(bytes(rframe.planes[0]))
    return trim_silence_pcm16(bytes(pcm), sample_rate=SAMPLE_RATE)


def write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)


async def generate_all(output_dir: Path, wait_prompts_path: Path, voice: str, rate: str, pitch: str) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    phrases = load_all_phrases(wait_prompts_path)
    sem = asyncio.Semaphore(4)
    records: list[dict] = []

    async def worker(phrase: str) -> dict:
        digest = hashlib.sha256(phrase.encode("utf-8")).hexdigest()
        filename = f"{digest}.wav"
        target = output_dir / filename
        async with sem:
            pcm = await synthesize_pcm(phrase, voice=voice, rate=rate, pitch=pitch)
        write_wav(target, pcm)
        duration = round(len(pcm) / (SAMPLE_RATE * 2), 2)
        return {
            "phrase": phrase,
            "file": filename,
            "bytes": target.stat().st_size,
            "duration_s": duration,
        }

    records = await asyncio.gather(*(worker(p) for p in phrases))
    manifest = {
        "voice": voice,
        "rate": rate,
        "pitch": pitch,
        "sample_rate": SAMPLE_RATE,
        "count": len(records),
        "items": records,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return records


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate child-voice WAV files for cat_collector.")
    parser.add_argument("--output", type=Path, default=repo_root / "data" / "collector" / "voice")
    parser.add_argument(
        "--wait-prompts",
        type=Path,
        default=repo_root / "src" / "cat_collector" / "static" / "wait-prompts.json",
    )
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--rate", default=DEFAULT_RATE)
    parser.add_argument("--pitch", default="+0Hz")
    args = parser.parse_args()

    records = asyncio.run(
        generate_all(
            output_dir=args.output,
            wait_prompts_path=args.wait_prompts,
            voice=args.voice,
            rate=args.rate,
            pitch=args.pitch,
        )
    )
    total_kb = round(sum(r["bytes"] for r in records) / 1024, 1)
    print(f"Generated {len(records)} WAV files ({total_kb} KB) with {args.voice} ({args.rate}) -> {args.output}")
    for r in records[:5]:
        print(f"  {r['file'][:12]} ({r['duration_s']}s): {r['phrase']}")


if __name__ == "__main__":
    main()
