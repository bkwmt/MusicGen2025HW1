import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

# ===============================================================
# A. Musicnn 所需的輔助模組
# ===============================================================
class Conv_V(nn.Module):
    # 垂直卷積 (Vertical Convolution)：音色偵測器
    def __init__(self, input_channels, output_channels, filter_shape):
        super(Conv_V, self).__init__()
        self.conv = nn.Conv2d(input_channels, output_channels, filter_shape,
                              padding=(0, filter_shape[1]//2))
        self.bn = nn.BatchNorm2d(output_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.bn(self.conv(x)))
        freq = x.size(2)
        out = nn.MaxPool2d((freq, 1), stride=(freq, 1))(x)
        out = out.squeeze(2)
        return out

class Conv_H(nn.Module):
    # 水平卷積 (Horizontal Convolution)：旋律/節奏偵測器
    def __init__(self, input_channels, output_channels, filter_length):
        super(Conv_H, self).__init__()
        self.conv = nn.Conv1d(input_channels, output_channels, filter_length,
                              padding=filter_length//2)
        self.bn = nn.BatchNorm1d(output_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        freq = x.size(2)
        out = nn.AvgPool2d((freq, 1), stride=(freq, 1))(x)
        out = out.squeeze(2)
        out = self.relu(self.bn(self.conv(out)))
        return out

class Conv_1d_Musicnn_Backend(nn.Module):
    # 這是專為 Musicnn 後端設計的 1D 卷積，不包含池化
    def __init__(self, input_channels, output_channels, shape=3, stride=1):
        super().__init__()
        self.conv = nn.Conv1d(input_channels, output_channels, shape, stride=stride, padding=shape//2)
        self.bn = nn.BatchNorm1d(output_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

# ===============================================================
# B. ShortChunkCNN & HarmonicCNN 所需的輔助模組 (ResNet Blocks)
# ===============================================================
class Res_2d(nn.Module):
    # 標準的 2D ResNet Block
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        
        # 如果維度或通道數因為 stride 或 out_channels 而改變，需要 shortcut 來匹配
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        shortcut = self.shortcut(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x += shortcut # 殘差連接
        return self.relu(x)

# (HarmonicCNN 需要的輔助模組定義較為複雜，這裡先用佔位符，若要訓練它再進行實作)
class HarmonicSTFT(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.n_harmonic = kwargs.get('n_harmonic', 6)
    def forward(self, x):
        # 這裡會有複雜的諧波濾波器計算，目前先返回一個形狀正確的假數據
        batch_size = x.shape[0]
        # (batch, n_harmonic, n_bins, n_frames)
        return torch.randn(batch_size, self.n_harmonic, 128, 157, device=x.device)

# ===============================================================
# C. 三個主要模型 (Main Models)
# ===============================================================

# --- 模型 1: Musicnn ---
class Musicnn(nn.Module):
    '''
    Pons et al. 2017
    End-to-end learning for music audio tagging at scale.
    This is the updated implementation of the original paper. Referred to the Musicnn code.
    https://github.com/jordipons/musicnn
    '''
    def __init__(self, sample_rate=16000, n_fft=2048, hop_length=512, n_mels=128, n_class=20):
        super(Musicnn, self).__init__()
        
        # --- 將頻譜轉換層加入模型 ---
        self.spec_transformer = nn.Sequential(
            torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
            ),
            torchaudio.transforms.AmplitudeToDB(),
            nn.BatchNorm2d(1)
        )

        # 前端
        m1 = Conv_V(1, 204, (int(0.7 * n_mels), 7))
        m2 = Conv_V(1, 204, (int(0.4 * n_mels), 7))
        m3 = Conv_H(1, 51, 129)
        m4 = Conv_H(1, 51, 65)
        m5 = Conv_H(1, 51, 33)
        self.layers = nn.ModuleList([m1, m2, m3, m4, m5])

        # 後端
        backend_channel = 64
        self.layer1 = Conv_1d_Musicnn_Backend(561, backend_channel, 7, 1) # 561 = 204+204+51+51+51
        self.layer2 = Conv_1d_Musicnn_Backend(backend_channel, backend_channel, 7, 1)
        self.layer3 = Conv_1d_Musicnn_Backend(backend_channel, backend_channel, 7, 1)

        # 全連接層
        dense_channel = 200
        self.dense1 = nn.Linear((561 + backend_channel * 3) * 2, dense_channel)
        self.bn = nn.BatchNorm1d(dense_channel)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.dense2 = nn.Linear(dense_channel, n_class)

    def forward(self, x):
        # --- 在 forward 的一開始先進行頻譜轉換 ---
        # 輸入 x 現在是 waveform，形狀 (batch, 1, num_samples)
        # 經過轉換後，x 變成頻譜圖，形狀 (batch, 1, n_mels, n_frames)
        x = self.spec_transformer(x)
        # 前端
        out_layers = [layer(x) for layer in self.layers]
        out = torch.cat(out_layers, dim=1)

        # 後端 + 殘差連接
        length = out.size(2)
        res1 = self.layer1(out)
        res2 = self.layer2(res1) + res1
        res3 = self.layer3(res2) + res2
        out = torch.cat([out, res1, res2, res3], 1)

        # 時間池化
        mp = nn.MaxPool1d(length)(out)
        avgp = nn.AvgPool1d(length)(out)
        out = torch.cat([mp, avgp], dim=1)
        out = out.squeeze(2)

        # 全連接層
        out = self.relu(self.bn(self.dense1(out)))
        out = self.dropout(out)
        logits = self.dense2(out)
        # (注意：這裡返回 logits，損失函數 CrossEntropyLoss 會自動處理 softmax)
        return logits

# --- Short-chunk CNN + Residual ---
class ShortChunkCNN_Res(nn.Module):
    '''
    Short-chunk CNN architecture with residual connections.
    https://github.com/minzwon/sota-music-tagging-models/blob/master/training/model.py
    '''
    def __init__(self, sample_rate=16000, n_fft=2048, hop_length=512, n_mels=128, n_channels=64, n_class=20):
        super().__init__()

        self.spec_transformer = nn.Sequential(
            torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
            ),
            torchaudio.transforms.AmplitudeToDB(),
            nn.BatchNorm2d(1)
        )
        
        # --- 【修改步驟：增強 SpecAugment 強度】 ---
        self.augmentation = nn.Sequential(
                torchaudio.transforms.TimeMasking(time_mask_param=80), 
                torchaudio.transforms.FrequencyMasking(freq_mask_param=24)  
            )
        # ------------------------------------------

        self.layer1 = Res_2d(1, n_channels, stride=2)
        self.layer2 = Res_2d(n_channels, n_channels, stride=2)
        self.layer3 = Res_2d(n_channels, n_channels * 2, stride=2)
        self.layer4 = Res_2d(n_channels * 2, n_channels * 2, stride=2)
        # self.layer5 = Res_2d(n_channels * 2, n_channels * 2, stride=2) 
        # self.layer6 = Res_2d(n_channels * 2, n_channels * 2, stride=2)
        self.layer5 = Res_2d(n_channels * 2, n_channels * 4, stride=2)
        
        # 全連接層
        self.dense1 = nn.Linear(n_channels * 4, n_channels * 4)
        self.bn = nn.BatchNorm1d(n_channels * 4)
        self.dense2 = nn.Linear(n_channels * 4, n_class)
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()

    def forward(self, x): # x 是 waveform

        x = self.spec_transformer(x) # 轉成頻譜圖
        
        if self.training: # 只在訓練時增強
            x = self.augmentation(x)
        # CNN
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        # x = self.layer6(x)
        # x = self.layer7(x)
        
        # 全局平均池化
        # 在時間和頻率維度上取平均，得到一個向量
        x = F.avg_pool2d(x, x.shape[2:])
        x = x.squeeze()

        # 全連接層
        x = self.dense1(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        logits = self.dense2(x)
        return logits

# --- 模型 3: Harmonic CNN (簡化版) ---
class HarmonicCNN(nn.Module):
    def __init__(self, n_channels=64, n_harmonic=6, n_class=20):
        super(HarmonicCNN, self).__init__()
        self.hstft = HarmonicSTFT(n_harmonic=n_harmonic)
        self.hstft_bn = nn.BatchNorm2d(n_harmonic)
        
        # CNN (使用 Res_2d)
        self.layer1 = Res_2d(n_harmonic, n_channels, stride=2)
        self.layer2 = Res_2d(n_channels, n_channels * 2, stride=2)
        self.layer3 = Res_2d(n_channels * 2, n_channels * 4, stride=2)
        
        # 全連接層
        self.dense = nn.Linear(n_channels * 4, n_class)

    def forward(self, x_waveform): # 注意：這個模型理論上應接收 waveform
        # (為了與我們的 Dataset 兼容，我們假設輸入仍是梅爾頻譜圖)
        # x = self.hstft_bn(self.hstft(x_waveform))
        # (這裡我們跳過 hstft，直接使用傳入的梅爾頻譜圖 x)
        x = x_waveform # 這裡的 x 實際上是 log_mel_spectrogram
        
        # CNN
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        # 全局平均池化
        x = F.avg_pool2d(x, x.shape[2:])
        x = x.squeeze()

        logits = self.dense(x)
        return logits

