import json
import os
from tqdm import tqdm

# --- 0. 自动清理旧的 YOLO 缓存 ---
cache_files = [
    '/home/610-sty/money/autodrive/bdd100k/images/100k/train.cache',
    '/home/610-sty/money/autodrive/bdd100k/images/100k/val.cache'
]
for cache in cache_files:
    if os.path.exists(cache):
        os.remove(cache)
        print(f"🗑️ 已自动清理缓存: {cache}")

# --- 1. 配置路径 ---
IMG_TRAIN_DIR = '/home/610-sty/money/autodrive/bdd100k/images/100k/train'
IMG_VAL_DIR = '/home/610-sty/money/autodrive/bdd100k/images/100k/val'

JSON_TRAIN_DIR = '/home/610-sty/money/autodrive/bdd100k/images/label/100k/train'
JSON_VAL_DIR = '/home/610-sty/money/autodrive/bdd100k/images/label/100k/val'

TXT_TRAIN_DIR = '/home/610-sty/money/autodrive/bdd100k/labels/100k/train'
TXT_VAL_DIR = '/home/610-sty/money/autodrive/bdd100k/labels/100k/val'

classes = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]

def process_alignment(img_dir, json_dir, output_labels_dir):
    os.makedirs(output_labels_dir, exist_ok=True)
    img_files = [os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.lower().endswith('.jpg')]
    print(f"找到图片数量: {len(img_files)}")

    count = 0
    valid_boxes = 0 # 统计提取到了多少个框
    
    for name in tqdm(img_files, desc=f"转换至 {os.path.basename(output_labels_dir)}"):
        json_path = os.path.join(json_dir, name + '.json')
        
        if os.path.exists(json_path):
            output_txt_path = os.path.join(output_labels_dir, name + '.txt')
            
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            with open(output_txt_path, 'w') as f_out:
                # ★ 核心修复：按照你发来的 JSON 结构进行逐层解析
                if 'frames' in data and len(data['frames']) > 0:
                    frame = data['frames'][0]
                    if 'objects' in frame:
                        for obj in frame['objects']:
                            # 我们只要带 box2d 的目标 (过滤掉 poly2d 的车道线等)
                            if 'box2d' in obj:
                                cls_name = obj['category']
                                if cls_name in classes:
                                    cls_id = classes.index(cls_name)
                                    box = obj['box2d']
                                    
                                    # YOLO 归一化 (x_center, y_center, width, height)
                                    x_center = (box['x1'] + box['x2']) / 2.0 / 1280
                                    y_center = (box['y1'] + box['y2']) / 2.0 / 720
                                    w = (box['x2'] - box['x1']) / 1280
                                    h = (box['y2'] - box['y1']) / 720
                                    
                                    f_out.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
                                    valid_boxes += 1
            count += 1
            
    print(f"✅ 成功处理: {count} 个文件，共提取 {valid_boxes} 个目标框！\n")

if __name__ == "__main__":
    print("=== 开始处理训练集 ===")
    process_alignment(IMG_TRAIN_DIR, JSON_TRAIN_DIR, TXT_TRAIN_DIR)
    
    print("=== 开始处理验证集 ===")
    process_alignment(IMG_VAL_DIR, JSON_VAL_DIR, TXT_VAL_DIR)