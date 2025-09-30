# prepare_dataframe.py
import json
import pandas as pd
from pathlib import Path

# --- CONFIGURATION ---
DATASET_ROOT = Path("./artist20")

# 根據 train_val 資料夾中的歌手順序建立一個固定的標籤對照表
# 這確保了每次執行的標籤都是一樣的
ARTISTS = sorted([p.name for p in (DATASET_ROOT / "train_val").iterdir() if p.is_dir()])
ARTIST_TO_LABEL = {artist: i for i, artist in enumerate(ARTISTS)}
# 為了提交時使用，我們也需要一個從數字標籤反查回歌手名稱的字典
LABEL_TO_ARTIST = {i: artist for artist, i in ARTIST_TO_LABEL.items()}


def create_train_val_df(json_path: Path):
    """從 train.json 或 val.json 建立 DataFrame。"""
    with open(json_path, 'r') as f:
        filepaths = [p.lstrip('./') for p in json.load(f)]

    records = []
    for p_str in filepaths:
        p = Path(p_str)
        artist = p.parts[1]
        album = p.parts[2]
        song_stem = p.stem
        
        filename_base = f"{artist}_{album}_{song_stem}"
        
        record = {
            "artist": artist,
            "label": ARTIST_TO_LABEL[artist],
            "filename_base": filename_base
        }
        records.append(record)
        
    return pd.DataFrame(records)

def create_test_df(test_dir: Path):
    """從 test 資料夾的結構建立 DataFrame。"""
    filepaths = sorted(test_dir.glob("*.mp3"))
    records = []
    for p in filepaths:
        song_stem = p.stem # e.g., "001", "002"
        
        # 測試集的 filename_base 比較單純
        filename_base = f"test_{song_stem}"
        
        record = {
            "id": song_stem, # 用於提交結果的 ID
            "filename_base": filename_base
        }
        records.append(record)

    return pd.DataFrame(records)


if __name__ == "__main__":
    print("正在從 json 和資料夾建立 DataFrames...")
    
    # 處理訓練集和驗證集
    train_df = create_train_val_df(DATASET_ROOT / "train.json")
    val_df = create_train_val_df(DATASET_ROOT / "val.json")
    
    # 處理盲測格式的測試集
    test_df = create_test_df(DATASET_ROOT / "test")

    # 儲存成 CSV 檔案，方便未來快速讀取
    train_df.to_csv(DATASET_ROOT / "train_split.csv", index=False)
    val_df.to_csv(DATASET_ROOT / "val_split.csv", index=False)
    test_df.to_csv(DATASET_ROOT / "test_split.csv", index=False)

    print("DataFrames 建立完成並已儲存成 CSV 檔案！")
    print("\n--- 訓練集 (train_split.csv) 預覽 ---")
    print(train_df.head())
    
    print("\n--- 驗證集 (val_split.csv) 預覽 ---")
    print(val_df.head())

    print("\n--- 測試集 (test_split.csv) 預覽 ---")
    print(test_df.head())
    
    print(f"\n訓練集總筆數: {len(train_df)}")
    print(f"驗證集總筆數: {len(val_df)}")
    print(f"測試集總筆數: {len(test_df)}")

    # 順便儲存標籤對照表，未來提交時會用到
    with open(DATASET_ROOT / "label_map.json", 'w') as f:
        json.dump({'label_to_artist': LABEL_TO_ARTIST}, f, indent=4)
    print("\n標籤對照表已儲存至 label_map.json")