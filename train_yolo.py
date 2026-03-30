from ultralytics import YOLO
import os

def clean_caches():
    """
    无死角清理 YOLO 缓存文件。
    YOLO 有时候会把 cache 建在父目录，有时候建在子目录，我们直接全部排查。
    """
    base_dirs = [
        '/home/610-sty/money/autodrive/bdd100k/images/100k',
        '/home/610-sty/money/autodrive/bdd100k/labels/100k'
    ]
    
    for base in base_dirs:
        for split in ['train.cache', 'val.cache']:
            cache_path = os.path.join(base, split)
            if os.path.exists(cache_path):
                os.remove(cache_path)
                print(f"🧹 已成功清理历史缓存: {cache_path}")

def main():
    # 1. 战前清理：强制删掉所有会误导 YOLO 的旧记忆
    print("=== 1. 环境清理 ===")
    clean_caches()

    # 2. 检查 YAML 配置是否存在
    yaml_path = '/home/610-sty/money/autodrive/bdd100k.yaml'
    if not os.path.exists(yaml_path):
        print(f"❌ 错误: 找不到配置文件 {yaml_path}")
        return
    print(f"✅ 配置文件就绪: {yaml_path}")

    # 3. 加载预训练模型
    print("\n=== 2. 加载模型 ===")
    model = YOLO('yolov8s.pt')  # 先用 s 版本快速跑出 baseline

    # 4. 引擎全开，开始训练
    print("\n=== 3. 启动训练 ===")
    # 针对你的 NVIDIA H20 (141GB 显存) 进行了参数优化
    results = model.train(
        data=yaml_path,
        epochs=100,           # 最大训练轮次
        imgsz=640,            # BDD100K 原始是 1280x720，640 是速度和精度的黄金平衡点
        batch=64,             # H20 显存极大，64 毫无压力，能显著加速并稳定梯度
        name='bdd100k_v8s_run1',  # 每次训练可以改个名字，防止覆盖
        project='/home/610-sty/money/autodrive/runs', # 统一结果输出目录
        pretrained=True,      # 必须开启，站在巨人的肩膀上
        optimizer='SGD',      # 经典且稳定的优化器
        amp=True,             # 自动混合精度，进一步提速且节省显存
        patience=50,          # 如果 50 轮 mAP 不再提升，自动早停 (Early Stopping)
        save_period=10,       # 每隔 10 轮保存一次权重，防止意外中断
        # device 不写，交由你的服务器动态分配机制管理
    )
    
    print("\n🎉 训练任务已成功启动！")

if __name__ == '__main__':
    main()