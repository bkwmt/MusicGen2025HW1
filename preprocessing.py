import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import librosa
import crepe
from tqdm import tqdm
import warnings

# 忽略 librosa 在載入 mp3 時可能出現的警告
warnings.filterwarnings('ignore', category=FutureWarning) # For librosa's mp3 load
warnings.filterwarnings('ignore', category=UserWarning) # For librosa's padding

# --- 1. CONFIGURATION (所有設定都在這裡修改) ---

# [請修改] 您的 artist20 資料集根目錄
# 這個目錄下應該包含 train_val/, vocals/, instrumentals/, train.json, val.json 等
DATASET_ROOT = Path("./artist20")

# [請修改] 您想要儲存所有處理後特徵的目錄
OUTPUT_DIR = Path("./processed_data")

# 音訊處理參數 (與論文一致)
SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

# 平行處理的 CPU 核心數 (可以設成您的 CPU 核心數)
NUM_WORKERS = 8

# --- 2. HELPER FUNCTIONS (輔助函式) ---

def get_corresponding_paths(original_mp3_path: Path):
    """
    根據原始 MP3 路徑，推導出對應的 vocal 和 instrumental WAV 路徑。
    例如: artist20/train_val/aerosmith/.../song.mp3 
    -> artist20/vocals/aerosmith/.../song.wav
    -> artist20/instrumentals/aerosmith/.../song.wav
    """
    # 從 './train_val/...' 這種相對路徑變為 'aerosmith/...'
    relative_part = original_mp3_path.relative_to(DATASET_ROOT / "train_val")
    
    vocal_path = DATASET_ROOT / "vocals" / relative_part
    instrumental_path = DATASET_ROOT / "instrumentals" / relative_part
    
    # 更換副檔名
    return vocal_path.with_suffix(".wav"), instrumental_path.with_suffix(".wav")

def get_melody_contour(melody_hz: np.ndarray, n_mels: int = N_MELS):
    """將 CREPE 產生的頻率(Hz)序列量化成 one-hot 編碼的旋律輪廓。"""
    # 建立梅爾頻率的「桶子」
    freq_bins = librosa.mel_frequencies(n_mels=n_mels, fmin=0.0, fmax=SAMPLE_RATE / 2)
    melody_contour = np.zeros((n_mels, len(melody_hz)), dtype=np.float32)
    
    for t, freq in enumerate(melody_hz):
        if freq > 0: # freq > 0 表示有偵測到音高
            # 找到最接近的頻率桶子
            bin_index = np.argmin(np.abs(freq_bins - freq))
            melody_contour[bin_index, t] = 1.0
            
    return melody_contour

# --- 3. CORE PROCESSING FUNCTION (核心處理函式) ---

def process_file(relative_path_str: str):
    """
    對單一歌曲進行所有特徵提取，並儲存結果。
    這個函式會被平行處理器呼叫。
    """
    try:
        # --- a. 準備路徑 ---
        original_path = DATASET_ROOT / Path(relative_path_str)
        vocal_path, instrumental_path = get_corresponding_paths(original_path)
        
        # 建立一個唯一的檔名，用於儲存所有特徵
        # e.g., aerosmith_Pump_01-Young_Lust
        artist = original_path.parts[-3]
        album = original_path.parts[-2]
        song_name = original_path.stem
        output_filename_base = f"{artist}_{album}_{song_name}"

        # --- b. 載入三種音訊 ---
        y_orig, _ = librosa.load(original_path, sr=SAMPLE_RATE, mono=True)
        y_vocal, _ = librosa.load(vocal_path, sr=SAMPLE_RATE, mono=True)
        y_instr, _ = librosa.load(instrumental_path, sr=SAMPLE_RATE, mono=True)

        # --- c. 計算三種頻譜圖 ---
        s_orig = librosa.feature.melspectrogram(y=y_orig, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH)
        s_vocal = librosa.feature.melspectrogram(y=y_vocal, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH)
        s_instr = librosa.feature.melspectrogram(y=y_instr, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH)
        
        # 轉換為對數刻度 (dB)
        log_s_orig = librosa.amplitude_to_db(s_orig, ref=np.max)
        log_s_vocal = librosa.amplitude_to_db(s_vocal, ref=np.max)
        log_s_instr = librosa.amplitude_to_db(s_instr, ref=np.max)

        # --- d. 提取並量化旋律 ---
        # crepe 的 step_size 單位是 ms
        step_size_ms = int((HOP_LENGTH / SAMPLE_RATE) * 1000)
        _, frequency, _, _ = crepe.predict(y_vocal, SAMPLE_RATE, step_size=step_size_ms, viterbi=True, verbose=0)
        
        # 對齊頻譜圖的時間長度
        target_len = log_s_vocal.shape[1]
        frequency = frequency[:target_len]
        
        melody = get_melody_contour(frequency)

        # --- e. 儲存所有特徵 ---
        # 確保輸出子資料夾存在
        (OUTPUT_DIR / "spectrograms" / "origin").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "spectrograms" / "vocals").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "spectrograms" / "instrumentals").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "melodies").mkdir(parents=True, exist_ok=True)

        np.save(OUTPUT_DIR / "spectrograms" / "origin" / f"{output_filename_base}.npy", log_s_orig)
        np.save(OUTPUT_DIR / "spectrograms" / "vocals" / f"{output_filename_base}.npy", log_s_vocal)
        np.save(OUTPUT_DIR / "spectrograms" / "instrumentals" / f"{output_filename_base}.npy", log_s_instr)
        np.save(OUTPUT_DIR / "melodies" / f"{output_filename_base}.npy", melody)

        return None # 成功時不需回傳
    
    except Exception as e:
        # 如果處理某個檔案時出錯，印出錯誤訊息並繼續處理下一個
        return f"Error processing {original_path.name}: {e}"

# --- 4. MAIN EXECUTION (主程式) ---

if __name__ == "__main__":
    print("--- 階段二：特徵提取 ---")
    
    # 讀取 train.json 和 val.json (假設未來還有 test.json)
    file_lists = {}
    for split_name in ["train", "val"]: # 您可以加上 "test"
        json_path = DATASET_ROOT / f"{split_name}.json"
        if json_path.exists():
            with open(json_path, 'r') as f:
                # 移除 './' 前綴，方便 pathlib 處理
                file_lists[split_name] = [p.lstrip('./') for p in json.load(f)]
            print(f"找到 {split_name}.json，包含 {len(file_lists[split_name])} 個檔案。")
        else:
            print(f"警告：找不到 {json_path}")
            
    all_files_to_process = [item for sublist in file_lists.values() for item in sublist]
    print(f"總計需要處理 {len(all_files_to_process)} 個檔案。")

    # 使用多核心平行處理
    print(f"\n使用 {NUM_WORKERS} 個 CPU 核心開始處理...")
    
    # 建立輸出主目錄
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    with mp.Pool(processes=NUM_WORKERS) as pool:
        # 使用 tqdm 顯示進度條
        results = list(tqdm(pool.imap_unordered(process_file, all_files_to_process), total=len(all_files_to_process)))

    print("\n--- 處理完成 ---")
    
    # 印出處理失敗的檔案
    errors = [r for r in results if r is not None]
    if errors:
        print(f"有 {len(errors)} 個檔案處理失敗：")
        for error in errors:
            print(error)
    else:
        print("所有檔案皆已成功處理！")
    
    print(f"所有特徵已儲存至：{OUTPUT_DIR.resolve()}")