import os
import torch
import torch.nn as nn
from torchvision import datasets, models
import torch.nn.functional as F
import cv2
from collections import Counter

# ===============================
# PATHLER
# ===============================
DATASET_PATH = r"C:\Users\muzcu\.cache\kagglehub\datasets\yasserhessein\the-kvasir-dataset\versions\1\kvasir-dataset-v2"
MODEL_PATH = "endoscopy_model.pth"
VIDEO_PATH = "05cf1dbe-08e5-4261-9bb3-28abbd346e2e.avi"

IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===============================
# CLASS İSİMLERİ
# ===============================
dataset = datasets.ImageFolder(DATASET_PATH)
class_names = dataset.classes

# ===============================
# MODEL
# ===============================
model = models.mobilenet_v2(pretrained=False)
model.classifier[1] = nn.Linear(1280, len(class_names))
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

print("\nModel yüklendi. Video analizine başlandı...\n")

# ===============================
# FRAME TAHMİN
# ===============================
def predict_frame(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (IMAGE_SIZE, IMAGE_SIZE))
    tensor = torch.tensor(frame_resized).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        probs = F.softmax(outputs, dim=1)[0]

    idx = torch.argmax(probs).item()
    return class_names[idx], probs[idx].item()

# ===============================
# VIDEO ANALİZ
# ===============================
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Video açılamadı!")
    exit()

frame_count = 0
SKIP_FRAMES = 10

history = []  # tüm tahminler burada tutulacak
last_label = ""
last_conf = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    if frame_count % SKIP_FRAMES == 0:
        label, confidence = predict_frame(frame)
        history.append((label, confidence))
        last_label = label
        last_conf = confidence

        # TERMINAL
        print(f"[FRAME {frame_count}] {label} | %{confidence*100:.2f}")

    # VIDEO ÜZERİNE YAZ
    if last_label:
        cv2.putText(
            frame,
            f"{last_label} (%{last_conf*100:.1f})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.imshow("Endoscopy AI - Video Analysis", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ===============================
# ÖZET ÇIKTI
# ===============================
print("\n========== ANALİZ ÖZETİ ==========")

labels_only = [l for l, _ in history]
counts = Counter(labels_only)

total = len(history)

for label, count in counts.items():
    print(f"{label}: {count} frame (%{(count/total)*100:.1f})")

if counts:
    most_common = counts.most_common(1)[0]
    print("\n>>> GENEL SONUÇ:")
    print(f"{most_common[0]} (%{(most_common[1]/total)*100:.1f})")

print("=================================")
