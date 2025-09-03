import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import mobilenet_v2
from torchvision.models import MobileNet_V2_Weights

import os
import glob
import cv2
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import r2_score
from tqdm import tqdm

# 🔹 데이터셋 클래스 정의
class STMapDataset(Dataset):
    def __init__(self, file_list, label_data, transform=None):
        self.file_list = file_list
        self.label_data = label_data
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_path = self.file_list[idx]
        img = cv2.imread(img_path)

        if img is None:
            print(f"❌ 이미지 로딩 실패: {img_path}")
            raise RuntimeError(f"Failed to read image at {img_path}")
        
        img = cv2.resize(img, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = torch.tensor(img).permute(2, 0, 1)

        # 🔹 확장자 제거 후 파일명 비교
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        base_name = "_".join(base_name.split("_")[:2]) + ".mp4"
        # print(base_name)
        # 🔹 label_data에서 해당 key가 있는지 확인 후 가져오기
        # _ 뒤로 버리고 .mp4로 변경해서 label_values에 넣기
       
        # 🔍 디버깅 출력 추가 (매핑 과정 확인)
        # print(f"🎯 base_name: {base_name}")  # STMap 파일명 (매핑 기준)
        # print(f"📂 label_data[{base_name}]: {self.label_data.get(base_name, 'Not Found')}")

        # ==================================================================
        # 1. 데이터 확장자 확인해서 잘 들어가는 지 디버깅 찍으면서 확인하기
        # 2. epoch = 100 
        # ==================================================================

        label_values = self.label_data.get(base_name, None)

        if base_name not in self.label_data:
            print(f"❌ 매핑 실패: {base_name} not in label_data")
        
        if label_values is not None and isinstance(label_values, list) and len(label_values) > 0:
            label_values  = label_values[0]  # 내부 리스트 해제 → [100, 80, 120]
            label_values = np.array(label_values, dtype=np.float32)[1:3]  # 2번째(이완기), 3번째(수축기)만 가져오기
            label = torch.tensor(label_values, dtype=torch.float32)  # 모든 수축/이완 값을 tensor로 변환
        else:
            label = torch.zeros((2), dtype=torch.float32)  # 기본값 (1개짜리 [0, 0] 텐서)

        # print("Image shape:", img.shape)  # 이미지 차원 확인
        # print("Image sample values:", img[0, 0, :5])  # 일부 픽셀값 확인
        # print("Label:", label)  # 혈압 값 확인
            
        return img, label


# 🔹 데이터 경로 및 라벨 데이터 로드
base_path = r"C:\visual code\rPPG-MAE\rPPG-MAE\dataset\STMap_cropped_resized(1)"
label_file = r"C:\visual code\rPPG-MAE\rPPG-MAE\dataset\mobilenetv2_regression.pth"

# 🔹 pkl 파일 로드 (라벨 데이터)
label_data = pd.read_pickle(label_file)

# 🔹 파일 목록 로드
file_list = glob.glob(os.path.join(base_path, "*.png"))

# 🔹 ID별로 나누기
ids = list(set([os.path.basename(file).split('_')[0] for file in file_list]))
train_ids, test_ids = train_test_split(ids, test_size=0.2, random_state=42, shuffle=False)

# 🔹 Train/Test 파일 분리
train_files = [file for file in file_list if os.path.basename(file).split('_')[0] in train_ids]
test_files = [file for file in file_list if os.path.basename(file).split('_')[0] in test_ids]

# 🔹 데이터셋 생성
train_dataset = STMapDataset(train_files, label_data)
test_dataset = STMapDataset(test_files, label_data)

# 🔹 DataLoader 설정
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

print(f"Train 데이터 개수: {len(train_dataset)}, Test 데이터 개수: {len(test_dataset)}")


# 🔹 MobileNetV2 기반 회귀 모델 정의
class MobileNetV2_Regressor(nn.Module):
    def __init__(self):
        super(MobileNetV2_Regressor, self).__init__()
        weights = MobileNet_V2_Weights.DEFAULT
        self.mobilenet = mobilenet_v2(weights=weights)

        # classifier 교체: 1000 → 2 (SBP, DBP)
        in_features = self.mobilenet.classifier[1].in_features
        self.mobilenet.classifier = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)  # [SBP, DBP]
        )

    def forward(self, x):
        return self.mobilenet(x)

# 🔹 학습 환경 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MobileNetV2_Regressor().to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

# 🔹 학습 루프
num_epochs = 20
recent_losses = []

from tqdm import tqdm

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}]", leave=True)

    for i, (images, labels) in enumerate(loop):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        loop.set_postfix(loss=running_loss / (i + 1))

    epoch_loss = running_loss / len(train_loader)
    print(f"✅ Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")

    # 🔹 조기 종료 조건 (최근 3개 epoch의 loss 변화 미미)
    recent_losses.append(epoch_loss)
    if len(recent_losses) > 3:
        recent_losses.pop(0)
    if len(recent_losses) == 3 and all(abs(recent_losses[i] - recent_losses[i-1]) < 0.5 for i in range(1, 3)):
        print(f"🛑 Loss 변화 없음 → 학습 조기 종료")
        break

# 🔹 모델 저장
torch.save(model.state_dict(), "mobilenetv2_regression.pth")
print("✅ 모델이 'mobilenetv2_regression.pth'로 저장되었습니다.")



# 🔹 예측값과 정답값 저장
pred_labels = {}

model.eval()
with torch.no_grad():
    for i, (images, labels) in enumerate(test_loader):
        images = images.to(device) 
        outputs = model(images)

        for j in range(len(images)):
            file_name = os.path.splitext(os.path.basename(test_dataset.file_list[i * test_loader.batch_size + j]))[0]
            pred = outputs[j].cpu().numpy().tolist()
            pred_labels[file_name] = pred

            if i == 0 and j == 0:
                print(f"📂 파일: {file_name}")
                print(f"🔮 예측값(pred): {pred}")

# 🔹 numpy 파일로 저장
np.save("pred_labels.npy", pred_labels)
print("✅ 예측값이 'pred_labels.npy'로 저장되었습니다.")

# ==================================================================
# 🔍 MAE, BHS, R² 평가
# ==================================================================

# 🔹 예측값 로드
pred_labels = np.load("pred_labels.npy", allow_pickle=True).item()

# 🔹 정답값 로드
label_data = pd.read_pickle(label_file)

# 🔹 파일명 기준으로 정답값 매칭
true_sbp, true_dbp = [], []
pred_sbp, pred_dbp = [], []

for file_name, pred_value in pred_labels.items():
    base_name = "_".join(file_name.split("_")[:2]) + ".mp4"
    
    if base_name in label_data:
        true_value = label_data[base_name][0]
        true_dbp.append(true_value[1])
        true_sbp.append(true_value[2])
        pred_dbp.append(pred_value[0])
        pred_sbp.append(pred_value[1])

# 🔹 NumPy 배열로 변환
true_sbp = np.array(true_sbp)
true_dbp = np.array(true_dbp)
pred_sbp = np.array(pred_sbp)
pred_dbp = np.array(pred_dbp)

# 🔹 MAE 계산
mae_sbp = np.mean(np.abs(true_sbp - pred_sbp))
mae_dbp = np.mean(np.abs(true_dbp - pred_dbp))

# 🔹 BHS 평가 함수
def bhs_evaluation(true_values, pred_values):
    abs_errors = np.abs(true_values - pred_values)
    percentages = [np.mean(abs_errors <= threshold) * 100 for threshold in [5, 10, 15]]
    
    if percentages[0] >= 60 and percentages[1] >= 85 and percentages[2] >= 95:
        grade = "A"
    elif percentages[0] >= 50 and percentages[1] >= 75 and percentages[2] >= 90:
        grade = "B"
    elif percentages[0] >= 40 and percentages[1] >= 65 and percentages[2] >= 85:
        grade = "C"
    else:
        grade = "D"

    return percentages, grade

# 🔹 BHS 수행
bhs_dbp, grade_dbp = bhs_evaluation(true_dbp, pred_dbp)
bhs_sbp, grade_sbp = bhs_evaluation(true_sbp, pred_sbp)

# 🔹 R² 계산
r2_dbp = r2_score(true_dbp, pred_dbp)
r2_sbp = r2_score(true_sbp, pred_sbp)

# 🔹 결과 출력
print("=== 이완기 혈압 BHS 평가 ===")
print(f"  <=5 : {bhs_dbp[0]:.2f}%")
print(f"  <=10: {bhs_dbp[1]:.2f}%")
print(f"  <=15: {bhs_dbp[2]:.2f}%")
print(f"  Grade: {grade_dbp}")

print("=== 수축기 혈압 BHS 평가 ===")
print(f"  <=5 : {bhs_sbp[0]:.2f}%")
print(f"  <=10: {bhs_sbp[1]:.2f}%")
print(f"  <=15: {bhs_sbp[2]:.2f}%")
print(f"  Grade: {grade_sbp}")

print("=== 추가 평가 지표 ===")
print(f"  이완기 - R²: {r2_dbp:.4f}, MAE: {mae_dbp:.4f}")
print(f"  수축기 - R²: {r2_sbp:.4f}, MAE: {mae_sbp:.4f}")
