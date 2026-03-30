from ultralytics import YOLO
import os

def clean_caches():
    """清理缓存，确保新模型读取数据不出错"""
    base_dirs = [
        '/home/610-sty/money/autodrive/bdd100k/images/100k',
        '/home/610-sty/money/autodrive/bdd100k/labels/100k'
    ]
    for base in base_dirs:
        for split in ['train.cache', 'val.cache']:
            cache_path = os.path.join(base, split)
            if os.path.exists(cache_path):
                os.remove(cache_path)

def main():
    print("=== 1. 环境清理 ===")
    clean_caches()

    yaml_path = '/home/610-sty/money/autodrive/bdd100k.yaml'

    # === 核心修改：指定本地的绝对路径 ===
    print("\n=== 2. 加载对比模型 (YOLOv5s) ===")
    # 直接指向你本地存放权重的真实路径，彻底跳过下载检测
    model = YOLO('/home/610-sty/money/autodrive/yolov8/yolov5su.pt')  

    print("\n=== 3. 启动 YOLOv5s 对比训练 ===")
    results = model.train(
        data=yaml_path,
        epochs=100,           
        imgsz=640,            
        batch=64,             # 保持和 baseline 完全相同的 batch size
        workers=8,            
        name='bdd100k_yolov5s_compare',  # 独立的保存文件夹名
        project='/home/610-sty/money/autodrive/runs', 
        pretrained=True,      
        optimizer='SGD',      
        amp=True,             
        patience=50,          
        save_period=10,       
    )
    
    print("\n🎉 YOLOv5s 对比训练任务已成功启动！")

if __name__ == '__main__':
    main()