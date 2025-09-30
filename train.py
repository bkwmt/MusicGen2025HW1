import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
from pathlib import Path
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import json

# 匯入我們自己寫的模組
import model
import dataset

# --- 1. CONFIGURATION (所有設定都在這裡修改) ---
class Config:
    DATASET_ROOT = Path("./artist20")
    PROCESSED_DATA_DIR = Path("./processed_data")
    OUTPUT_DIR = Path("./output")
    NUM_CLASSES = 20
    BATCH_SIZE = 1024
    LEARNING_RATE = 0.00005
    EPOCHS = 1800
    EARLY_STOP_PATIENCE = 80
    TRAIN_ORIGIN = True
    TRAIN_VOCAL = True
    TRAIN_REMIX = True
    SEGMENT_FRAMES = 157

# --- 2. HELPER FUNCTIONS (輔助函式) ---

def calculate_topk_accuracy(outputs, targets, k=1):
    batch_size = targets.size(0)
    _, pred = outputs.topk(k, 1, True, True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
    return correct_k.mul_(100.0 / batch_size).item()

def plot_history(history, save_path):
    """繪製訓練過程的損失與準確率變化圖"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    epochs = range(1, len(history['loss']) + 1)

    # 繪製訓練損失
    ax1.plot(epochs, history['loss'], 'b-o', label='Training Loss')
    ax1.set_title('Training Loss Curve')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # 繪製驗證準確率
    ax2.plot(epochs, history['val_top1_acc'], 'r-o', label='Validation Top-1 Accuracy')
    ax2.plot(epochs, history['val_top3_acc'], 'g--o', label='Validation Top-3 Accuracy')
    ax2.set_title('Validation Accuracy Curve')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"\n訓練過程圖表已儲存至：{save_path}")

# --- 3. MAIN TRAINING FUNCTION (主要訓練函式) ---

def main():
    cfg = Config()
    cfg.OUTPUT_DIR.mkdir(exist_ok=True)
    (cfg.OUTPUT_DIR / "checkpoints").mkdir(exist_ok=True)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("偵測到 Apple Silicon GPU (MPS)，將使用 GPU 進行加速。")
    else:
        device = torch.device("cpu")
        print("未偵測到可用 GPU，將使用 CPU 進行運算。")
    
    print("正在載入標籤對照表...")
    with open(cfg.DATASET_ROOT / "label_map.json", 'r') as f:
        label_map = json.load(f)
    LABEL_TO_ARTIST = {int(k): v for k, v in label_map['label_to_artist'].items()}
    ARTIST_TO_LABEL = {v: k for k, v in LABEL_TO_ARTIST.items()}

    print("正在準備資料集與 DataLoader...")
    train_df = pd.read_csv(cfg.DATASET_ROOT / "train_split.csv")
    val_df = pd.read_csv(cfg.DATASET_ROOT / "val_split.csv")

    vocal_audio_directory = cfg.DATASET_ROOT / "vocals"

    train_origin_dataset = dataset.SingerDataset(
        dataframe=train_df,
        spec_dir=cfg.PROCESSED_DATA_DIR / "spectrograms" / "origin",
        mel_dir=cfg.PROCESSED_DATA_DIR / "melodies",
        segment_frames=cfg.SEGMENT_FRAMES,
        mode='train'
    )
    train_vocal_dataset = dataset.SingerDataset(
        dataframe=train_df,
        spec_dir=cfg.PROCESSED_DATA_DIR / "spectrograms" / "vocals",
        mel_dir=cfg.PROCESSED_DATA_DIR / "melodies",
        segment_frames=cfg.SEGMENT_FRAMES,
        mode='train'
    )
    train_accomp_dataset = dataset.SingerDataset(
        dataframe=train_df,
        spec_dir=cfg.PROCESSED_DATA_DIR / "spectrograms" / "instrumentals",
        mel_dir=cfg.PROCESSED_DATA_DIR / "melodies",
        segment_frames=cfg.SEGMENT_FRAMES,
        mode='train'
    )
    
    val_dataset = dataset.SingerDataset(
    dataframe=val_df,
    spec_dir=cfg.PROCESSED_DATA_DIR / "spectrograms" / "origin",
    mel_dir=cfg.PROCESSED_DATA_DIR / "melodies",
    mode='eval'
    )   

    train_origin_loader = DataLoader(train_origin_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True)
    train_vocal_loader = DataLoader(train_vocal_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True)
    train_accomp_loader = DataLoader(train_accomp_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False) # 驗證時 batch_size=1
    
    print("正在初始化模型...")
    net = model.CRNNM(classes_num=cfg.NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=cfg.LEARNING_RATE)

    history = {"loss": [], "val_top1_acc": [], "val_top3_acc": []}
    best_val_acc = 0.0
    epochs_no_improve = 0
    
    print("--- 開始訓練 ---")
    for epoch in range(cfg.EPOCHS):
        net.train()
        running_loss = 0.0
        
        total_steps = 0
        if cfg.TRAIN_ORIGIN: total_steps += len(train_origin_loader)
        if cfg.TRAIN_VOCAL: total_steps += len(train_vocal_loader)
        if cfg.TRAIN_REMIX: total_steps += len(train_vocal_loader)
        
        progress_bar = tqdm(total=total_steps, desc=f"Epoch {epoch + 1}/{cfg.EPOCHS}")

        if cfg.TRAIN_ORIGIN:
            for spec, mel, labels in train_origin_loader:
                spec, mel, labels = spec.to(device), mel.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs, _ = net(spec, mel)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                progress_bar.update(1)

        if cfg.TRAIN_VOCAL:
            for spec, mel, labels in train_vocal_loader:
                spec, mel, labels = spec.to(device), mel.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs, _ = net(spec, mel)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                progress_bar.update(1)

        if cfg.TRAIN_REMIX:
            for (vocal_spec, vocal_mel, labels), (accomp_spec, _, _) in zip(train_vocal_loader, train_accomp_loader):
                vocal_spec, vocal_mel, labels = vocal_spec.to(device), vocal_mel.to(device), labels.to(device)
                accomp_spec = accomp_spec.to(device)

                # The "shuffle-and-remix" logic below is adapted from Hsieh, et al. (2020).
                remix_spec = 10.0 * torch.log10(10.0**(vocal_spec / 10.0) + 10.0**(accomp_spec / 10.0))

                optimizer.zero_grad()
                outputs, _ = net(remix_spec, vocal_mel)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                progress_bar.update(1)
        
        progress_bar.close()

        net.eval()
        val_predictions = {}
        val_ground_truth = {}
        
        with torch.no_grad():
            for spec_full, mel_full, label, filename_base in tqdm(val_loader, desc="Validating"):
                spec_full, mel_full, label = spec_full.to(device), mel_full.to(device), label.to(device)
                num_frames = spec_full.shape[3]
                segment_votes = []
                for start_frame in range(0, num_frames, cfg.SEGMENT_FRAMES):
                    end_frame = start_frame + cfg.SEGMENT_FRAMES
                    if end_frame > num_frames: continue
                    spec_seg = spec_full[:, :, :, start_frame:end_frame]
                    mel_seg = mel_full[:, :, :, start_frame:end_frame]
                    outputs, _ = net(spec_seg, mel_seg)
                    segment_votes.append(outputs.squeeze().cpu().numpy())
                if segment_votes:
                    avg_scores = np.mean(segment_votes, axis=0)
                    final_pred = np.argmax(avg_scores)
                    top3_preds = np.argsort(avg_scores)[-3:][::-1]
                    val_predictions[filename_base[0]] = (final_pred, top3_preds)
                    val_ground_truth[filename_base[0]] = label.item()

        true_labels = list(val_ground_truth.values())
        pred_top1 = [v[0] for v in val_predictions.values()]
        pred_top3 = [v[1] for v in val_predictions.values()]

        val_top1_acc = 100 * sum(1 for true, pred in zip(true_labels, pred_top1) if true == pred) / len(true_labels) if true_labels else 0
        val_top3_acc = 100 * sum(1 for true, pred in zip(true_labels, pred_top3) if true in pred) / len(true_labels) if true_labels else 0
        
        avg_loss = running_loss / total_steps if total_steps > 0 else 0
        print(f"Epoch {epoch + 1}/{cfg.EPOCHS} - Loss: {avg_loss:.4f} | Val Top-1 Acc: {val_top1_acc:.2f}% | Val Top-3 Acc: {val_top3_acc:.2f}%")
        
        history["loss"].append(avg_loss)
        history["val_top1_acc"].append(val_top1_acc)
        history["val_top3_acc"].append(val_top3_acc)

        if val_top1_acc > best_val_acc:
            best_val_acc = val_top1_acc
            epochs_no_improve = 0
            torch.save(net.state_dict(), cfg.OUTPUT_DIR / "checkpoints" / "best_model.pth")
            print(f"Validation accuracy improved. Saving model to {cfg.OUTPUT_DIR / 'checkpoints' / 'best_model.pth'}")
        else:
            epochs_no_improve += 1
        
        if epochs_no_improve >= cfg.EARLY_STOP_PATIENCE:
            print("Early stopping triggered.")
            break
            
    print("\n--- 訓練完成 ---")
    plot_history(history, cfg.OUTPUT_DIR / "training_history.png")
    
    print(f"載入最佳模型 (Val Top-1 Acc: {best_val_acc:.2f}%) 進行最終評估...")
    net.load_state_dict(torch.load(cfg.OUTPUT_DIR / "checkpoints" / "best_model.pth"))
    net.eval()
    
    cm = confusion_matrix(true_labels, pred_top1)
    artist_labels = [name for name, i in sorted(ARTIST_TO_LABEL.items(), key=lambda item: item[1])]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=artist_labels, yticklabels=artist_labels, cmap='Blues')
    plt.title('Validation Set Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    confusion_matrix_path = cfg.OUTPUT_DIR / "validation_confusion_matrix.png"
    plt.savefig(confusion_matrix_path)
    print(f"混淆矩陣已儲存至：{confusion_matrix_path}")

if __name__ == "__main__":
    main()