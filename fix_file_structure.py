import pandas as pd
from pathlib import Path
import shutil
from tqdm import tqdm

def get_correct_path_map():
    """
    從 JSON 檔案建立一個 {歌名: 正確相對路徑} 的對應字典。
    例如: {'01-Intro': 'aerosmith/Get_a_Grip'}
    """
    project_root = Path(__file__).resolve().parent
    data_root = project_root / "artist20"
    train_json_path = data_root / "train.json"
    val_json_path = data_root / "val.json"
    
    all_relative_paths = pd.read_json(train_json_path)[0].tolist() + pd.read_json(val_json_path)[0].tolist()
    
    path_map = {}
    for rel_path_str in all_relative_paths:
        p = Path(rel_path_str)
        # parts: [ '.', 'train_val', 'artist', 'album', 'song.mp3' ]
        # 我們假設路徑結構是固定的
        artist = p.parts[2]
        album = p.parts[3]
        song_stem = p.stem
        
        # 建立 歌名 -> 藝人/專輯 的對應關係
        path_map[song_stem] = Path(artist) / Path(album)
        
    return path_map

def fix_structure(directory_to_fix, path_map):
    """
    修正指定資料夾下的檔案結構。
    """
    print(f"\n[*] 正在檢查並修正資料夾: {directory_to_fix}")
    
    # 掃描目前資料夾下的所有 .wav 檔案 (包含子資料夾)
    # 預期結構是 [album]/[song].wav
    files_to_move = list(directory_to_fix.rglob('*.wav'))
    
    if not files_to_move:
        print("[!] 在此路徑下沒有找到任何 .wav 檔案，已跳過。")
        return

    for old_path in tqdm(files_to_move, desc=f"Fixing {directory_to_fix.name}"):
        song_stem = old_path.stem
        
        if song_stem in path_map:
            # 查到這首歌正確的路徑
            correct_relative_path = path_map[song_stem]
            
            # 建立正確的目標資料夾
            new_dir = directory_to_fix / correct_relative_path
            new_dir.mkdir(parents=True, exist_ok=True)
            
            # 組合出新的檔案路徑
            new_path = new_dir / old_path.name
            
            # 移動檔案
            shutil.move(str(old_path), str(new_path))
        else:
            print(f"[!] 警告：在對應表中找不到歌曲 '{song_stem}'，已跳過。")

    # 清理可能遺留下來的空資料夾
    print("[*] 開始清理空的舊資料夾...")
    for item in directory_to_fix.iterdir():
        if item.is_dir() and not any(item.iterdir()):
            print(f"  [-] 刪除空資料夾: {item}")
            item.rmdir()
            
    print(f"[*] {directory_to_fix.name} 資料夾修正完成。")


if __name__ == '__main__':
    # 建立歌名與正確路徑的對應表
    correct_map = get_correct_path_map()
    
    project_root = Path(__file__).resolve().parent
    data_root = project_root / "artist20"
    
    # 需要被修正的兩個資料夾
    vocals_dir = data_root / "vocals"
    instrumentals_dir = data_root / "instrumentals"
    
    # 依序修正這兩個資料夾
    fix_structure(vocals_dir, correct_map)
    fix_structure(instrumentals_dir, correct_map)
    
    print("\n[!] 所有檔案結構修正完畢！")