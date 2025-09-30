from pathlib import Path
from tqdm import tqdm
import demucs.separate  # <-- 直接 import demucs 的分離模組

def separate_audio_files():
    """
    使用 demucs 函式庫，透過呼叫其 main 函式來進行音源分離。
    """
    # --- 1. 設定路徑 (維持不變) ---
    # __file__ 是指當前這個腳本檔案的路徑
    project_root = Path(__file__).resolve().parent
    input_dir = project_root / "artist20" / "train_val"
    output_dir = project_root / "artist20" / "separated"
    
    print(f"[*] 輸入音檔路徑: {input_dir}")
    print(f"[*] 輸出音檔路徑: {output_dir}")
    print("-" * 30)

    # --- 2. 尋找所有 mp3 檔案 (維持不變) ---
    audio_files = list(input_dir.rglob('*.mp3'))
    print(f"[+] 總共找到 {len(audio_files)} 個音檔需要處理。")
    print("-" * 30)

    # --- 3. 迴圈處理每一個檔案 ---
    for file_path in tqdm(audio_files, desc="Processing Songs"):
        # 將命令列參數組裝成一個 list of strings
        args = [
            "-d", "cpu", # <-- 在這裡加入強制使用 CPU 的參數
            "-o", str(output_dir),
            "--two-stems", "vocals",
            str(file_path)
        ]

        try:
            demucs.separate.main(args)
        except Exception as e:
            # 如果 demucs 內部出錯，印出錯誤訊息並中斷
            print("\n" + "="*50)
            print("!!! Demucs 執行失敗 !!!")
            print(f"[*] 處理檔案時出錯: {file_path}")
            print(f"\n--- 錯誤訊息 ---")
            print(e)
            print("="*50 + "\n")
            print("[!] 腳本已中斷。")
            break

if __name__ == '__main__':
    separate_audio_files()