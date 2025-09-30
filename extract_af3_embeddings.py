# --- extract_af3_embeddings.py ---

import torch
import torchaudio
import sys
from pathlib import Path

SPACE_LLAVA_PARENT = Path("./af3_space")
if (SPACE_LLAVA_PARENT / "llava").exists():
    sys.path.insert(0, str(SPACE_LLAVA_PARENT))  # 讓本地 llava 蓋過 pip 安裝的版本

import llava
import json
from tqdm import tqdm
import warnings
from peft.peft_model import PeftModel

warnings.filterwarnings("ignore", category=UserWarning)

home_dir = Path.home()

# --- 1. CONFIGURATION ---

DATASET_ROOT = Path("./artist20")
OUTPUT_DIR_EMBEDDINGS = Path("./processed_data/af3_embeddings")

local_model_path = home_dir / "models/nvidia/audio-flamingo-3"

# --- 2. HELPER FUNCTIONS ---

def load_wav(path, target_sr=16000):
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)  # mono
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.squeeze(0), target_sr

def find_projector_module(model: torch.nn.Module):
    for name in ["sound_mm_projector", "audio_projector", "projector"]:
        if hasattr(model, name):
            return getattr(model, name)
    for full_name, module in model.named_modules():
        if "projector" in full_name.lower():
            return module
    raise RuntimeError("找不到 projector 模組！")

# --- 3. MAIN EXECUTION ---

if __name__ == "__main__":
    print(f"正在從 '{local_model_path}' 載入 AF3 模型...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 載入模型 (依官方 demo)
    model = llava.load(str(local_model_path), model_base=None)
    model = model.to(device)
    model.eval()

    # 如果需要套用 "thinking" LoRA：
    stage35 = local_model_path / "stage35"
    if stage35.exists():
        model = PeftModel.from_pretrained(
            model,
            str(stage35),
            device_map="auto" if device.type == "cuda" else None,
            torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        )
        model.eval()
        print("已套用 stage35 LoRA")

    # 掛 forward hook 抓 projector 輸出
    projector = find_projector_module(model)
    captured = {"output": None}

    def hook_fn(module, inputs, output):
        captured["output"] = output[0] if isinstance(output, (list, tuple)) else output

    hook = projector.register_forward_hook(hook_fn)

    OUTPUT_DIR_EMBEDDINGS.mkdir(parents=True, exist_ok=True)

    # 準備檔案列表
    all_files_to_process = []
    for split_name in ["train", "val"]:
        json_path = DATASET_ROOT / f"{split_name}.json"
        if json_path.exists():
            with open(json_path, "r") as f:
                relative_paths = json.load(f)
            for rel_path in relative_paths:
                parts = Path(rel_path).parts
                vocal_rel_path = Path("vocals") / Path(*parts[1:]).with_suffix(".wav")
                all_files_to_process.append(vocal_rel_path)

    print(f"總計需要提取 {len(all_files_to_process)} 個純人聲音訊的特徵。")

    gen_cfg = getattr(model, "default_generation_config", None)
    if gen_cfg is not None:
        gen_cfg.max_new_tokens = 1
        gen_cfg.temperature = 0.0

    # --- 抽特徵 ---
    print("\n--- 開始提取特徵 ---")
    for vocal_path_rel in tqdm(all_files_to_process):
        audio_path = DATASET_ROOT / vocal_path_rel

        artist = audio_path.parts[-3]
        album = audio_path.parts[-2]
        song_name = audio_path.stem
        output_filename_base = f"{artist}_{album}_{song_name}"
        output_path = OUTPUT_DIR_EMBEDDINGS / f"{output_filename_base}.pt"

        if output_path.exists():
            continue

        try:
            wav, sr = load_wav(audio_path)

            # 暫存到檔案給 llava.Sound 用
            tmp_path = audio_path.parent / f".__tmp_{song_name}.wav"
            torchaudio.save(str(tmp_path), wav.unsqueeze(0), sr)

            sound = llava.Sound(str(tmp_path))
            _ = model.generate_content([sound, "<sound>\n."], generation_config=gen_cfg)

            if captured["output"] is None:
                raise RuntimeError("forward hook 沒抓到 projector 輸出")

            feat = captured["output"].detach()
            if feat.dim() == 3:
                feat = feat.squeeze(0)  # (T, D)

            # 平均池化成一個向量
            embedding = feat.mean(dim=0)
            torch.save(embedding.cpu(), output_path)

            tmp_path.unlink(missing_ok=True)

        except Exception as e:
            print(f"處理 {audio_path.name} 時出錯: {e}")

    hook.remove()
    print(f"\n✅ 所有 AF3 特徵已存到: {OUTPUT_DIR_EMBEDDINGS.resolve()}")
