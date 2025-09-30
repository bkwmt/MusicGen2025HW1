import pandas as pd
from pathlib import Path
import shutil
from tqdm import tqdm

def get_correct_path_map():
    """
    從 JSON 檔案建立一個 {歌名: 正確相對路徑} 的對應字典 (穩健版)。
    """
    project_root = Path(__file__).resolve().parent
    data_root = project_root / "artist20"
    train_json_path = data_root / "train.json"
    val_json_path = data_root / "val.json"
    
    all_relative_paths = pd.read_json(train_json_path)[0].tolist() + pd.read_json(val_json_path)[0].tolist()
    
    path_map = {}
    for rel_path_str in all_relative_paths:
        # 使用字串切割，這比 Path.parts 更可靠
        # "./train_val/queen/News_Of_The_World/09-Who_Needs_You.mp3"
        # -> ['.', 'train_val', 'queen', 'News_Of_The_World', '09-Who_Needs_You.mp3']
        parts = rel_path_str.split('/')
        
        try:
            # 找到 'train_val' 的位置，後面的就是我們需要的
            base_index = parts.index('train_val')
            artist = parts[base_index + 1]
            album = parts[base_index + 2]
            song_stem = Path(parts[-1]).stem
            
            # 建立 歌名 -> 藝人/專輯 的對應關係
            path_map[song_stem] = Path(artist) / Path(album)
        except (ValueError, IndexError):
            print(f"[!] 警告：路徑 '{rel_path_str}' 格式不符，已跳過。")
            continue
            
    return path_map

def fix_structure(directory_to_fix, path_map):
    """
    修正指定資料夾下的檔案結構。
    """
    print(f"\n[*] 正在檢查並修正資料夾: {directory_to_fix}")
    
    # 掃描目前所有層級的 .wav 檔案
    files_to_move = list(directory_to_fix.rglob('*.wav'))
    
    if not files_to_move:
        print("[!] 在此路徑下沒有找到任何 .wav 檔案，已跳過。")
        return

    for old_path in tqdm(files_to_move, desc=f"Fixing {directory_to_fix.name}"):
        song_stem = old_path.stem
        
        if song_stem in path_map:
            correct_relative_path = path_map[song_stem]
            new_dir = directory_to_fix / correct_relative_path
            new_dir.mkdir(parents=True, exist_ok=True)
            new_path = new_dir / old_path.name
            
            # 為了避免檔案已存在而出錯，我們先檢查
            if not new_path.exists():
                shutil.move(str(old_path), str(new_path))
        else:
            print(f"[!] 警告：在對應表中找不到歌曲 '{song_stem}'，已跳過 {old_path}。")

def cleanup_empty_dirs(directory):
    """
    遞迴地刪除所有空的子資料夾。
    """
    print(f"[*] 開始清理 {directory} 中空的舊資料夾...")
    for dirpath, dirnames, filenames in os.walk(directory, topdown=False):
        if not dirnames and not filenames:
            try:
                print(f"  [-] 刪除空資料夾: {dirpath}")
                os.rmdir(dirpath)
            except OSError as e:
                print(f"  [!] 刪除失敗: {e}")

if __name__ == '__main__':
    import os # cleanup 需要 os 模組
    
    print("[*] 步驟一：建立正確的路徑對應表...")
    correct_map = get_correct_path_map()
    
    project_root = Path(__file__).resolve().parent
    data_root = project_root / "artist20"
    
    vocals_dir = data_root / "vocals"
    instrumentals_dir = data_root / "instrumentals"
    
    print("\n[*] 步驟二：開始修正檔案位置...")
    fix_structure(vocals_dir, correct_map)
    fix_structure(instrumentals_dir, correct_map)
    
    print("\n[*] 步驟三：開始清理空的殘留資料夾...")
    cleanup_empty_dirs(vocals_dir)
    cleanup_empty_dirs(instrumentals_dir)
    
    print("\n[!] 所有檔案結構修正完畢！")