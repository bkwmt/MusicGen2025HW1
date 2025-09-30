import pandas as pd
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import random
import re

# --- 1. CONFIGURATION (主要調整區) ---
DATASET_ROOT = Path("./artist20")
VOCAL_AUDIO_DIR = DATASET_ROOT / "vocals"
TRAIN_CSV_PATH = DATASET_ROOT / "train_split.csv"

# --- 【修改點 1】VAD 門檻值 ---
# 我們將門檻值從 0.01 提高到了 0.015
RMS_THRESHOLD = 0.02

# --- 【修改點 2】輸出路徑分流 ---
OUTPUT_DIR = Path("./check_output")
VALID_CLIPS_DIR = OUTPUT_DIR / "valid_clips"
INVALID_CLIPS_DIR = OUTPUT_DIR / "invalid_clips"

# 自動建立資料夾
VALID_CLIPS_DIR.mkdir(parents=True, exist_ok=True)
INVALID_CLIPS_DIR.mkdir(parents=True, exist_ok=True)

# 音訊基本參數
SAMPLE_RATE = 16000
HOP_LENGTH = 512
SEGMENT_FRAMES = 157

# --- 2. 核心函式 (已整合所有修正) ---
def parse_path_info(row):
    filename_base = row['filename_base']
    artist = row['artist']
    temp_str = filename_base.replace(f"{artist}_", "", 1)
    match = re.search(r'_(?=\d{2}-)', temp_str)
    if match:
        split_index = match.start()
        album = temp_str[:split_index]
        song_stem = temp_str[split_index+1:]
    else:
        parts = temp_str.rsplit('_', 1)
        album = parts[0]
        song_stem = parts[1]
    return artist, album, song_stem

def check_song(filename_base: str, df: pd.DataFrame):
    print("="*60)
    print(f"🎤 正在檢查歌曲: {filename_base}")
    print(f"設定的 RMS 門檻值: {RMS_THRESHOLD}")
    print("="*60)

    song_row = df[df['filename_base'] == filename_base].iloc[0]
    artist, album, song_stem = parse_path_info(song_row)
    vocal_wav_path = VOCAL_AUDIO_DIR / artist / album / f"{song_stem}.wav"

    if not vocal_wav_path.exists():
        print(f"❌ 錯誤: 找不到音檔 {vocal_wav_path}")
        return
        
    y_vocal, sr = librosa.load(vocal_wav_path, sr=SAMPLE_RATE, mono=True)
    total_samples = len(y_vocal)
    segment_samples = SEGMENT_FRAMES * HOP_LENGTH
    
    # 根據音訊長度計算總 frames
    total_frames = total_samples // HOP_LENGTH

    if total_frames < SEGMENT_FRAMES:
        print("歌曲長度不足一個片段，跳過檢查。")
        return

    print(f"音檔總長度: {total_samples / SAMPLE_RATE:.2f} 秒")
    print(f"共可切成 { (total_frames - SEGMENT_FRAMES) // 39 + 1 } 個片段進行分析 (步長39)。\n") # 估算片段數
    
    valid_segments_count = 0
    invalid_segments_count = 0
    
    # --- 【修改點 3】窗口移動步長 ---
    # 每次移動窗口長度的 1/4 (157 / 4 ≈ 39)，而不是移動 1 frame
    FRAME_STEP = 39 

    # 使用新的步長來產生 start_frame
    for i, start_frame in enumerate(range(0, total_frames - SEGMENT_FRAMES + 1, FRAME_STEP)):
        start_sample = start_frame * HOP_LENGTH
        end_sample = start_sample + segment_samples
        
        if end_sample > total_samples: continue
        
        segment_audio = y_vocal[start_sample:end_sample]
        rms = np.sqrt(np.mean(segment_audio**2))
        start_time = start_sample / SAMPLE_RATE
        end_time = end_sample / SAMPLE_RATE
        
        if rms > RMS_THRESHOLD:
            status = "✅ VALID"
            valid_segments_count += 1
            output_path = VALID_CLIPS_DIR / f"{Path(filename_base).stem}_seg{i:03d}.wav"
            sf.write(output_path, segment_audio, SAMPLE_RATE)
        else:
            status = "❌ INVALID"
            invalid_segments_count += 1
            output_path = INVALID_CLIPS_DIR / f"{Path(filename_base).stem}_seg{i:03d}.wav"
            sf.write(output_path, segment_audio, SAMPLE_RATE)
            
        print(f"片段 {i:03d} ({start_time:05.1f}s - {end_time:05.1f}s): RMS = {rms:.6f} -> {status}")

    print("\n--- 檢查總結 ---")
    total_checked = valid_segments_count + invalid_segments_count
    valid_ratio = (valid_segments_count / total_checked) * 100 if total_checked > 0 else 0
    print(f"在 {total_checked} 個片段中，找到 {valid_segments_count} 個有效 (VALID) 片段。")
    print(f"有效片段比例: {valid_ratio:.2f}%")
    print(f"\n音檔片段已分別儲存至 '{VALID_CLIPS_DIR}' 和 '{INVALID_CLIPS_DIR}' 資料夾。")


# --- 3. 執行區 (已整合所有修正) ---
if __name__ == "__main__":
    # --- 【修改點 4】鎖定特定歌手 ---
    # 設定成歌手名字，就會從該歌手的歌曲中隨機挑選。
    # 設定成 None，就會從所有歌手中隨機挑選。
    ARTIST_TO_CHECK = "creedence_clearwater_revival"

    # 手動指定單一歌曲的優先級最高
    FILENAME_BASE_TO_CHECK = None

    df_train = pd.read_csv(TRAIN_CSV_PATH)
    song_to_check = None

    if FILENAME_BASE_TO_CHECK:
        song_to_check = FILENAME_BASE_TO_CHECK
    elif ARTIST_TO_CHECK:
        print(f"🎯 已鎖定歌手: {ARTIST_TO_CHECK}。將從其歌曲中隨機抽樣。")
        artist_songs_df = df_train[df_train['artist'] == ARTIST_TO_CHECK]
        if not artist_songs_df.empty:
            song_to_check = random.choice(artist_songs_df['filename_base'].tolist())
        else:
            print(f"❌ 錯誤: 在訓練集中找不到歌手 '{ARTIST_TO_CHECK}'。")
            exit()
    else:
        print("未指定特定歌手，將從所有歌曲中隨機抽樣。")
        song_to_check = random.choice(df_train['filename_base'].tolist())

    if song_to_check:
        check_song(song_to_check, df_train)