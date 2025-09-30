import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import random
from pathlib import Path
import warnings


warnings.filterwarnings('ignore', category=UserWarning)

class SingerDataset(Dataset):
    """
    客製化的 Dataset 類別。
    - 訓練模式 (mode='train'): 從完整的歌曲頻譜圖中，隨機回傳 5 秒片段。
    - 評估模式 (mode='eval'): 回傳完整的歌曲特徵。
    """
    # --- 【修改】__init__ 方法不再需要 vocal_audio_dir 和 rms_threshold ---
    def __init__(self, dataframe: pd.DataFrame, spec_dir: Path, mel_dir: Path,
                 sample_rate: int = 16000,
                 hop_length: int = 512,
                 segment_frames: int = 157,
                 mode='train'):
        """
        初始化 Dataset。
        """
        self.df = dataframe
        self.spec_dir = spec_dir
        self.mel_dir = mel_dir
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.segment_frames = segment_frames
        self.mode = mode
        
        self.df = self.df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        filename_base = row['filename_base']
        label = row['label']

        spec_path = self.spec_dir / f"{filename_base}.npy"
        mel_path = self.mel_dir / f"{filename_base}.npy"
        
        spectrogram = torch.from_numpy(np.load(spec_path)).float()
        melody = torch.from_numpy(np.load(mel_path)).float()
        
        if self.mode == 'train':
            # --- 【核心修改】還原成最簡單的隨機裁切邏輯 ---
            
            # 1. 獲取頻譜圖的總長度 (有多少個 time frame)
            total_frames = spectrogram.shape[1]

            # 2. 確保歌曲長度足夠切割出一個片段
            if total_frames > self.segment_frames:
                # 隨機選擇一個起始點
                max_start_frame = total_frames - self.segment_frames
                start_frame = random.randint(0, max_start_frame)
                
                # 進行裁切
                end_frame = start_frame + self.segment_frames
                spectrogram = spectrogram[:, start_frame:end_frame]
                melody = melody[:, start_frame:end_frame]
            else:
                # 如果歌曲片段不足，就在後面補上 0 (padding)
                pad_width = self.segment_frames - total_frames
                spectrogram = torch.nn.functional.pad(spectrogram, (0, pad_width), 'constant', 0)
                melody = torch.nn.functional.pad(melody, (0, pad_width), 'constant', 0)
            
            # 加上 channel 維度以符合模型輸入需求
            spectrogram = spectrogram.unsqueeze(0)
            melody = melody.unsqueeze(0)
            
            return spectrogram, melody, torch.tensor(label, dtype=torch.long)
            
        else: # 'eval' or 'test' mode
            # 評估模式維持不變，一樣是回傳完整的歌曲
            spectrogram = spectrogram.unsqueeze(0)
            melody = melody.unsqueeze(0)
            return spectrogram, melody, torch.tensor(label, dtype=torch.long), filename_base