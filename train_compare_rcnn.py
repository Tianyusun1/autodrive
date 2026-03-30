import os
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from PIL import Image
from tqdm import tqdm

# --- 1. 自定义数据集 (增加无效框过滤) ---
class BDDYoloDataset(Dataset):
    def __init__(self, img_dir, label_dir):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.imgs = [img for img in os.listdir(img_dir) if img.endswith('.jpg')]
        self.imgs = [img for img in self.imgs if os.path.exists(os.path.join(label_dir, img.replace('.jpg', '.txt')))]

    def __getitem__(self, idx):
        img_name = self.imgs[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_path = os.path.join(self.label_dir, img_name.replace('.jpg', '.txt'))

        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        img_tensor = torchvision.transforms.functional.to_tensor(img)

        boxes = []
        labels = []
        
        with open(label_path, 'r') as f:
            for line in f.readlines():
                class_id, x_center, y_center, width, height = map(float, line.strip().split())
                
                xmin = (x_center - width / 2) * w
                ymin = (y_center - height / 2) * h
                xmax = (x_center + width / 2) * w
                ymax = (y_center + height / 2) * h
                
                # ★ 核心修复：过滤宽度或高度 <= 0 的脏数据
                # 同时处理浮点数精度问题，确保 xmax 严格大于 xmin，ymax 严格大于 ymin
                if (xmax - xmin) > 1.0 and (ymax - ymin) > 1.0: 
                    boxes.append([xmin, ymin, xmax, ymax])
                    labels.append(int(class_id) + 1)

        # 再次确认：如果过滤后框没了，必须提供合法的空 Tensor 结构
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = torch.tensor([idx])

        return img_tensor, target

    def __len__(self):
        return len(self.imgs)

# --- 为了处理空目标图片，需要过滤掉它们或给网络特殊处理 ---
# Faster R-CNN 训练时如果不喜欢空目标，我们在 collate_fn 过滤掉纯背景图
def collate_fn(batch):
    # 过滤掉 target["boxes"] 为空的样本 (只训练有物体的图)
    batch = [b for b in batch if len(b[1]["boxes"]) > 0]
    if len(batch) == 0:
        return None, None # 外层循环需加判断跳过
    return tuple(zip(*batch))

# --- 2. 训练主函数 ---
def main():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"=== 正在使用设备: {device} ===")

    train_img_dir = '/home/610-sty/money/autodrive/bdd100k/images/100k/train'
    train_label_dir = '/home/610-sty/money/autodrive/bdd100k/labels/100k/train'

    dataset = BDDYoloDataset(train_img_dir, train_label_dir)
    data_loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=8, collate_fn=collate_fn)

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights='DEFAULT')
    num_classes = 11
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)

    num_epochs = 20 
    save_dir = '/home/610-sty/money/autodrive/runs/bdd100k_faster_rcnn'
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        valid_batches = 0
        
        progress_bar = tqdm(data_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_data in progress_bar:
            # 兼容全空 batch 的情况
            if batch_data[0] is None:
                continue
                
            images, targets = batch_data
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss += losses.item()
            valid_batches += 1
            progress_bar.set_postfix({'loss': losses.item()})

        avg_loss = epoch_loss / valid_batches if valid_batches > 0 else 0
        print(f"Epoch [{epoch+1}/{num_epochs}] 平均 Loss: {avg_loss:.4f}")
        
        if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
            torch.save(model.state_dict(), os.path.join(save_dir, f'faster_rcnn_epoch_{epoch+1}.pth'))

if __name__ == '__main__':
    main()