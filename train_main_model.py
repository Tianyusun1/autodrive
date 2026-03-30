from ultralytics import YOLO
import os

def main():
    print("=== 1. 加载自定义主模型 (YOLOv8-Custom-P2) ===")
    
    # 🌟 重点：这里直接加载我们刚刚写好的改进版 yaml 网络结构
    model = YOLO('/home/610-sty/money/autodrive/yolov8_custom.yaml') 
    
    # 将标准 yolov8s 的预训练权重加载进来，匹配层会自动吸收权重，不匹配的新层会随机初始化
    model.load('yolov8s.pt') 

    print("\n=== 2. 启动改进版主模型训练 ===")
    results = model.train(
        data='/home/610-sty/money/autodrive/bdd100k.yaml',
        epochs=100,           
        imgsz=640,            
        batch=48,             # 因为增加了检测头，网络变大，batch 稍微降一点到 48 确保稳妥
        workers=8,            
        name='bdd100k_Ours_P2Head',  # 你的主干名字
        project='/home/610-sty/money/autodrive/runs', 
        optimizer='SGD',      
        amp=True,             
        patience=50,          
        save_period=10,       
    )
    
    print("\n🎉 你论文的主模型已成功启动训练！")

if __name__ == '__main__':
    main()