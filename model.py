"""
This script defines the CRNNM model architecture for singer identification.

Reference:
    Hsieh, T. H., et al. (2020). "Addressing the Confounds of 
    Accompaniments in Singer Identification". 
    In Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP).
    arXiv:2002.06817
    Code: https://github.com/bill317996/Singer-identification-in-artist20
"""
import torch
import torch.nn as nn

class CRNNM(nn.Module):
    """
    Convolutional Recurrent Neural Network with Melody (CRNNM)
    這份實作嚴格遵循了論文中的 Figure 1 架構圖。
    """
    def __init__(self, classes_num=20):
        super(CRNNM, self).__init__()

        # --- 共用的激活函數 ---
        self.elu = nn.ELU()

        # --- 1. 梅爾頻譜圖分支 (Spectrogram Branch) ---
        # 這部分與論文中的基準 CRNN 模型結構相同
        self.spec_conv1 = nn.Conv2d(1, 64, kernel_size=(3, 3), padding=1)
        self.spec_bn1 = nn.BatchNorm2d(64)
        self.spec_pool1 = nn.MaxPool2d(kernel_size=(2, 2))
        self.spec_drop1 = nn.Dropout(0.1)

        self.spec_conv2 = nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1)
        self.spec_bn2 = nn.BatchNorm2d(128)
        self.spec_pool2 = nn.MaxPool2d(kernel_size=(4, 2))
        self.spec_drop2 = nn.Dropout(0.1)

        self.spec_conv3 = nn.Conv2d(128, 128, kernel_size=(3, 3), padding=1)
        self.spec_bn3 = nn.BatchNorm2d(128)
        self.spec_pool3 = nn.MaxPool2d(kernel_size=(4, 2))
        self.spec_drop3 = nn.Dropout(0.1)
        
        self.spec_conv4 = nn.Conv2d(128, 128, kernel_size=(3, 3), padding=1)
        self.spec_bn4 = nn.BatchNorm2d(128)
        self.spec_pool4 = nn.MaxPool2d(kernel_size=(4, 2))
        self.spec_drop4 = nn.Dropout(0.1)

        # --- 2. 旋律特徵分支 (Melody Branch) ---
        # 論文中提到，為了簡潔，旋律分支採用了與頻譜圖分支相同的架構
        self.mel_conv1 = nn.Conv2d(1, 64, kernel_size=(3, 3), padding=1)
        self.mel_bn1 = nn.BatchNorm2d(64)
        self.mel_pool1 = nn.MaxPool2d(kernel_size=(2, 2))
        self.mel_drop1 = nn.Dropout(0.1)

        self.mel_conv2 = nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1)
        self.mel_bn2 = nn.BatchNorm2d(128)
        self.mel_pool2 = nn.MaxPool2d(kernel_size=(4, 2))
        self.mel_drop2 = nn.Dropout(0.1)

        self.mel_conv3 = nn.Conv2d(128, 128, kernel_size=(3, 3), padding=1)
        self.mel_bn3 = nn.BatchNorm2d(128)
        self.mel_pool3 = nn.MaxPool2d(kernel_size=(4, 2))
        self.mel_drop3 = nn.Dropout(0.1)
        
        self.mel_conv4 = nn.Conv2d(128, 128, kernel_size=(3, 3), padding=1)
        self.mel_bn4 = nn.BatchNorm2d(128)
        self.mel_pool4 = nn.MaxPool2d(kernel_size=(4, 2))
        self.mel_drop4 = nn.Dropout(0.1)

        # --- 3. GRU 和分類層 (Shared Layers) ---
        # 兩個分支的輸出會被合併 (concatenate)，所以 GRU 的輸入特徵維度是 128 (頻譜) + 128 (旋律) = 256
        self.gru = nn.GRU(input_size=256, hidden_size=128, num_layers=2, batch_first=True)
        self.dropout_gru = nn.Dropout(0.3)
        self.fc = nn.Linear(128, classes_num) # 全連接層 (Dense Layer)

    def forward(self, x_spec, x_mel):
        # x_spec: 頻譜圖輸入, shape: (batch, 1, n_mels, time_steps)
        # x_mel: 旋律特徵輸入, shape: (batch, 1, n_mels, time_steps)

        # --- 處理頻譜圖分支 ---
        x = self.spec_drop1(self.spec_pool1(self.elu(self.spec_bn1(self.spec_conv1(x_spec)))))
        x = self.spec_drop2(self.spec_pool2(self.elu(self.spec_bn2(self.spec_conv2(x)))))
        x = self.spec_drop3(self.spec_pool3(self.elu(self.spec_bn3(self.spec_conv3(x)))))
        out_spec = self.spec_drop4(self.spec_pool4(self.elu(self.spec_bn4(self.spec_conv4(x)))))
        
        # --- 處理旋律特徵分支 ---
        y = self.mel_drop1(self.mel_pool1(self.elu(self.mel_bn1(self.mel_conv1(x_mel)))))
        y = self.mel_drop2(self.mel_pool2(self.elu(self.mel_bn2(self.mel_conv2(y)))))
        y = self.mel_drop3(self.mel_pool3(self.elu(self.mel_bn3(self.mel_conv3(y)))))
        out_mel = self.mel_drop4(self.mel_pool4(self.elu(self.mel_bn4(self.mel_conv4(y)))))

        # --- 合併兩個分支的輸出 ---
        # 論文圖中的 "+" 符號代表 channel-wise concatenation
        # out_spec 和 out_mel 的 shape 都是 (batch, 128, 1, time_steps_after_pooling)
        # 我們在 channel 維度 (dim=1) 上合併它們
        combined = torch.cat([out_spec, out_mel], dim=1) # shape -> (batch, 256, 1, time_steps)
        
        # --- 準備輸入 GRU ---
        # GRU 需要的輸入格式是 (batch, sequence_length, features)
        # 我們將 channel 和 freq 維度合併成 feature 維度
        # (batch, 256, 1, time_steps) -> (batch, time_steps, 256 * 1)
        x = combined.squeeze(2)  # 移除維度為 1 的 freq 維度 -> (batch, 256, time_steps)
        x = x.permute(0, 2, 1) # 交換維度 -> (batch, time_steps, 256)
        
        # --- 通過 GRU ---
        x, _ = self.gru(x)
        x = self.dropout_gru(x)
        
        # --- 通過全連接層進行分類 ---
        # 我們只取 GRU 最後一個時間點的輸出來進行分類
        x = x[:, -1, :] # (batch, 128)
        embedding = x # 這個可以作為聲音片段的「嵌入向量」
        output = self.fc(x)

        return output, embedding