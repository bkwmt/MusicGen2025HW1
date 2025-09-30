# -*- coding: utf-8 -*-
"""
AF3 feature extractor (using llava + forward hook).
依賴: pip install torch torchaudio tqdm llava peft huggingface_hub
用法:
  python af3_extract_features.py --in ./wavs --out ./features \
      --model ~/models/nvidia/audio-flamingo-3 --use_think 0
"""

import argparse
import os
from pathlib import Path
import torch
import torchaudio
from tqdm import tqdm
import llava
from peft import PeftModel

SAMPLE_RATE = 16000
CHUNK_SECONDS = 30
# 你也可以用 --chunk_seconds 在命令列改

def load_wav(path: Path, target_sr=SAMPLE_RATE) -> torch.Tensor:
    wav, sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)  # mono
    wav = wav.squeeze(0)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav

def chunk_waveform(wav: torch.Tensor, sr: int, chunk_seconds: int):
    chunk_len = chunk_seconds * sr
    T = wav.shape[-1]
    chunks = []
    for start in range(0, T, chunk_len):
        end = min(start + chunk_len, T)
        if end - start >= sr:  # 至少 1 秒才處理，太短就略過
            chunks.append(wav[start:end])
    return chunks

def find_projector_module(model: torch.nn.Module):
    """
    嘗試尋找 AF3 的 projector（音訊→LLM 空間的 adaptor）。
    常見名稱：sound_mm_projector / projector / audio_projector
    """
    # 先嘗試幾個常見屬性
    for name in ["sound_mm_projector", "audio_projector", "projector"]:
        if hasattr(model, name) and isinstance(getattr(model, name), torch.nn.Module):
            return getattr(model, name), f".{name}"

    # 遍歷 named_modules，找名字含 projector 的
    for full_name, module in model.named_modules():
        lname = full_name.lower()
        if "projector" in lname or "mm_projector" in lname:
            return module, f".{full_name}"

    # 找不到就回傳 None
    return None, None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_dir", type=str, required=True, help="輸入音檔資料夾 (wav/flac/mp3 皆可)")
    parser.add_argument("--out", dest="out_dir", type=str, required=True, help="輸出特徵資料夾")
    parser.add_argument("--model", dest="model_dir", type=str, required=True, help="AF3 根目錄（含 sound_tower/ stage35/ 等）")
    parser.add_argument("--use_think", type=int, default=0, help="是否套用 stage35 LoRA (0/1)")
    parser.add_argument("--chunk_seconds", type=int, default=CHUNK_SECONDS, help="每段切片長度（秒），預設30")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    model_dir = Path(args.model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 載入 AF3 基礎模型（與 HF Demo 相同作法）
    #    llava.load 會讀取 model_dir 下的結構並建立整個多模態模型
    model = llava.load(str(model_dir), model_base=None)
    model = model.to(args.device)
    model.eval()

    # 2)（可選）套用 stage35 LoRA（"thinking" 能力）
    if args.use_think:
        stage35 = model_dir / "stage35"
        if not stage35.exists():
            print("⚠️ 找不到 stage35/ 目錄，改為不套用 LoRA。")
        else:
            model = PeftModel.from_pretrained(
                model,
                str(stage35),
                device_map="auto" if args.device.startswith("cuda") else None,
                torch_dtype=torch.float16 if args.device.startswith("cuda") else torch.float32,
            )
            model.eval()

    # 3) 嘗試找到 projector 模組，並掛 forward hook
    projector, proj_name = find_projector_module(model)
    if projector is None:
        raise RuntimeError("找不到 projector 模組（sound_mm_projector / audio_projector）。請回報 model.named_modules() 的清單來協助定位。")

    captured = {"output": None}
    def hook_fn(module, inputs, output):
        # output 形狀預期為 (B, T', D) 或 list/tuple（取第一個）
        captured["output"] = output[0] if isinstance(output, (list, tuple)) else output

    hook = projector.register_forward_hook(hook_fn)

    # 4) 產生一個非常短的 generation_config，讓 model 跑最小推論以觸發音訊分支
    gen_cfg = getattr(model, "default_generation_config", None)
    if gen_cfg is None:
        class _Cfg:  # fallback
            max_new_tokens = 1
            temperature = 0.0
        gen_cfg = _Cfg()
    else:
        # 務必避免長生成，讓速度快、只為了觸發前向
        gen_cfg = gen_cfg
        setattr(gen_cfg, "max_new_tokens", 1)
        setattr(gen_cfg, "temperature", 0.0)

    # 5) 收集待處理檔案
    audio_exts = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg"}
    files = sorted([p for p in in_dir.iterdir() if p.suffix.lower() in audio_exts])

    if not files:
        print(f"在 {in_dir} 找不到音檔。支援的副檔名：{sorted(audio_exts)}")
        return

    # 6) 外層進度條：逐檔處理
    pbar_all = tqdm(files, desc="整體進度", unit="file")

    for audio_path in pbar_all:
        try:
            wav = load_wav(audio_path, SAMPLE_RATE)
            chunks = chunk_waveform(wav, SAMPLE_RATE, args.chunk_seconds)
            if not chunks:
                print(f"⚠️ {audio_path.name} 太短，略過。")
                continue

            # 單歌進度條（以切片為單位）
            with tqdm(total=len(chunks), desc=f"處理 {audio_path.name}", unit="chunk") as pbar_song:
                feats_list = []
                for i, w in enumerate(chunks):
                    # 將每個 chunk 暫存到檔案，交給 llava.Sound 讀（llava 目前介面走檔案較穩）
                    tmp_wav = audio_path.parent / f".__af3_tmp_{os.getpid()}_{i}.wav"
                    torchaudio.save(str(tmp_wav), w.unsqueeze(0), SAMPLE_RATE, encoding="PCM_S", bits_per_sample=16)

                    try:
                        # 觸發模型：<sound> + 最短 prompt
                        sound = llava.Sound(str(tmp_wav))
                        _ = model.generate_content([sound, "<sound>\n."], generation_config=gen_cfg)

                        # 從 hook 擷取 projector 輸出
                        if captured["output"] is None:
                            raise RuntimeError("forward hook 沒有擷取到 projector 輸出。")
                        # 移到 CPU、切成 2D（time, dim），並收集
                        out = captured["output"].detach()
                        if out.dim() == 3:
                            out = out.squeeze(0)  # (T', D)
                        feats_list.append(out.cpu())

                    finally:
                        # 清理暫存
                        try:
                            tmp_wav.unlink(missing_ok=True)
                        except Exception:
                            pass

                    # 更新單歌進度
                    pbar_song.update(1)

            # 串接所有 chunk 的特徵
            if feats_list:
                feats = torch.cat(feats_list, dim=0)  # (sum_T', D)
                out_path = out_dir / f"{audio_path.stem}.pt"
                torch.save(feats, out_path)

        except Exception as e:
            print(f"❌ {audio_path.name} 失敗：{e}")

    # 收尾
    hook.remove()
    print(f"✅ 完成，特徵已存於：{out_dir}")

if __name__ == "__main__":
    main()
