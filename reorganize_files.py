import pandas as pd
from pathlib import Path
import shutil
from tqdm import tqdm

def load_paths_from_json(json_path):
    """從 JSON 檔案中只讀取路徑列表。"""
    df = pd.read_json(json_path)
    return df[0].tolist()

def reorganize_separated_files():
    """
    將 demucs 產生的、以歌名為資料夾的檔案，
    重新整理回以「藝人/專輯」為結構的資料夾。
    """
    project_root = Path(__file__).resolve().parent
    data_root = project_root / "artist20"
    
    # --- 1. 設定來源與目標路徑 ---
    demucs_output_dir = data_root / "separated" / "htdemucs"
    
    # 新的、整理好的檔案要存放的地方
    vocals_dest_dir = data_root / "vocals"
    instrumentals_dest_dir = data_root / "instrumentals"
    
    # 建立目標資料夾 (如果不存在的話)
    vocals_dest_dir.mkdir(exist_ok=True)
    instrumentals_dest_dir.mkdir(exist_ok=True)
    
    print(f"[*] Demucs 輸出路徑: {demucs_output_dir}")
    print(f"[*] 新的人聲路徑: {vocals_dest_dir}")
    print(f"[*] 新的伴奏路徑: {instrumentals_dest_dir}")
    print("-" * 30)

    # --- 2. 載入完整的歌曲清單 ---
    # 我們合併訓練集和驗證集，確保所有檔案都被整理
    train_json_path = data_root / "train.json"
    val_json_path = data_root / "val.json"
    all_relative_paths = load_paths_from_json(train_json_path) + load_paths_from_json(val_json_path)
    
    print(f"[+] 總共找到 {len(all_relative_paths)} 首歌曲需要整理。")
    print("-" * 30)

    # --- 3. 迴圈整理每一個檔案 ---
    moved_count = 0
    missing_count = 0
    for rel_path_str in tqdm(all_relative_paths, desc="Reorganizing Files"):
        # rel_path_str 的格式是 "./train_val/queen/News_Of_The_World/09-Who_Needs_You.mp3"
        rel_path = Path(rel_path_str)
        
        # 從原始路徑中提取我們需要的資訊
        artist = rel_path.parts[2]
        album = rel_path.parts[3]
        song_filename_stem = rel_path.stem # "09-Who_Needs_You"
        
        # --- 組合出來源和目標路徑 ---
        # 來源路徑 (demucs 產生的檔案)
        source_folder = demucs_output_dir / song_filename_stem
        source_vocal_path = source_folder / "vocals.wav"
        source_instrumental_path = source_folder / "no_vocals.wav"
        
        # 目標路徑 (我們要整理過去的地方)
        dest_artist_album_vocal_dir = vocals_dest_dir / artist / album
        dest_artist_album_instrumental_dir = instrumentals_dest_dir / artist / album
        
        # 建立目標路徑中的子資料夾
        dest_artist_album_vocal_dir.mkdir(parents=True, exist_ok=True)
        dest_artist_album_instrumental_dir.mkdir(parents=True, exist_ok=True)
        
        dest_vocal_path = dest_artist_album_vocal_dir / f"{song_filename_stem}.wav"
        dest_instrumental_path = dest_artist_album_instrumental_dir / f"{song_filename_stem}.wav"
        
        # --- 執行移動和重新命名 ---
        if source_vocal_path.exists() and source_instrumental_path.exists():
            shutil.move(str(source_vocal_path), str(dest_vocal_path))
            shutil.move(str(source_instrumental_path), str(dest_instrumental_path))
            # 順便把 demucs 產生的空資料夾刪掉
            shutil.rmtree(str(source_folder))
            moved_count += 1
        else:
            print(f"[!] 警告：找不到 {source_folder} 的分離檔案，已跳過。")
            missing_count += 1

    print("-" * 30)
    print("[*] 檔案整理完成！")
    print(f"[+] 成功移動 {moved_count} 組檔案。")
    print(f"[-] 發現 {missing_count} 個遺失的檔案。")


if __name__ == '__main__':
    reorganize_separated_files()