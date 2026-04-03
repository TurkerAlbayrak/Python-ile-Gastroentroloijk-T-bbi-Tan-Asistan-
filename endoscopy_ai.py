import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
import torch.nn.functional as F
import cv2

# ===============================
# DATASET PATH (sadece class isimleri için)
# ===============================
DATASET_PATH = r"C:\Users\muzcu\.cache\kagglehub\datasets\yasserhessein\the-kvasir-dataset\versions\1\kvasir-dataset-v2"
MODEL_PATH = "endoscopy_model.pth"

IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===============================
# TRANSFORM
# ===============================
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

# ===============================
# CLASS İSİMLERİNİ YÜKLE
# ===============================
dataset = datasets.ImageFolder(DATASET_PATH, transform=transform)
class_names = dataset.classes
num_classes = len(class_names)

print("Sınıflar:", class_names)

# ===============================
# MODEL OLUŞTUR
# ===============================
model = models.mobilenet_v2(pretrained=False)
model.classifier[1] = nn.Linear(1280, num_classes)
model = model.to(DEVICE)

# ===============================
# EĞİTİLMİŞ MODELİ YÜKLE
# ===============================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Eğitilmiş model bulunamadı!")

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

print("\nModel yüklendi. Test modunda.\n")

# ===============================
# TEST FONKSİYONU
# ===============================
def predict_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Görüntü okunamadı!")
        return

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = torch.tensor(image).permute(2, 0, 1).float() / 255.0
    image = image.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probs = F.softmax(outputs, dim=1)[0]

    print("\nTANI DESTEK ÇIKTISI:")
    for cls, prob in zip(class_names, probs):
        print(f"{cls}: %{prob.item() * 100:.2f}")

# ===============================
# TEST
# ===============================
TEST_IMAGE = "normalcecum.jpg"

if os.path.exists(TEST_IMAGE):
    predict_image(TEST_IMAGE)
else:
    print("test.jpg bulunamadı.")
