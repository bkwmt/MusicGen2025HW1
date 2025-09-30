import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
import pandas as pd
import random
import torch.nn as nn

# --- 將 Dataset Class 和 load_metadata 函式放在這裡 ---

class Artist20Dataset(Dataset):
    def __init__(self, df, segment_length_sec=5, sample_rate=16000, is_train=False):
        self.df = df
        self.sample_rate = sample_rate
        self.num_samples = segment_length_sec * self.sample_rate
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        audio_path = self.df['full_path'].iloc[idx]
        label = self.df['label'].iloc[idx]
        
        try:
            waveform, sr = torchaudio.load(audio_path)
        except Exception as e:
            print(f"錯誤：無法讀取檔案 {audio_path}: {e}")
            # 回傳一個靜音的音訊和假標籤，避免訓練中斷
            return torch.zeros((1, self.num_samples)), torch.tensor(0, dtype=torch.long)

        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        if waveform.shape[1] < self.num_samples:
            padding = self.num_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        else:
            start_index = random.randint(0, waveform.shape[1] - self.num_samples)
            waveform = waveform[:, start_index : start_index + self.num_samples]
            
        # --- 【新增步驟：在波形層面增強】 ---
        # 如果是訓練模式，就對 waveform 加入微量高斯噪聲
        if self.is_train:
            noise_strength = 0.005 # 可以微調的噪聲強度
            noise = torch.randn_like(waveform) * noise_strength
            waveform += noise
        # ------------------------------------
            
        return waveform, torch.tensor(label, dtype=torch.long)


def load_metadata(json_path, data_root_dir):
    df = pd.read_json(json_path)
    df.rename(columns={0: 'path'}, inplace=True)
    df['artist'] = df['path'].str.split('/').str[2]
    df['full_path'] = df['path'].apply(lambda p: data_root_dir / p)
    return df