import os
import gc
import torch
from ultralytics import YOLO

if __name__ == "__main__":
    # 1. 设置路径
    config_dir = r"D:\ShoesDetection\v8-pro"
    data_path = r"D:\ShoesDetection\datasets\data.yaml"

    # 2. 只训练下面列出的文件
    selected_yaml = [
        # "yolov8-Dysample+GAM.yaml",
        # "yolov8-GAM.yaml",
       # "yolov8-Dysample.yaml",
        "yolov8.yaml",
        # "yolov8-VanillaNet.yaml",
        # "yolov8-shufflenet-gam-dysample.yaml",
    ]

    # 3. 只保留白名单里的 yaml 文件
    yaml_files = [f for f in os.listdir(config_dir) if f.endswith(".yaml") and f in selected_yaml]

    print(f"检测到共有 {len(yaml_files)} 个配置文件准备开始训练...")
    print("本次将训练以下模型：")
    for f in yaml_files:
        print(f"   → {f}")

    if not yaml_files:
        print("❌ 没有找到任何匹配的白名单文件，请检查 selected_yaml 列表！")
        raise SystemExit(1)

    # 4. 循环训练
    for i, yaml_name in enumerate(yaml_files, start=1):
        yaml_path = os.path.join(config_dir, yaml_name)
        exp_name = yaml_name.replace(".yaml", "")

        print(f"\n{'=' * 60}")
        print(f"正在进行第 {i}/{len(yaml_files)} 个任务: {yaml_name}")
        print(f"{'=' * 60}\n")

        model = YOLO(model=yaml_path)

        try:
            model.train(
                data=data_path,
                imgsz=640,
                epochs=100,
                batch=8,
                workers=8,
                device='0',
                optimizer='SGD',
                # lr0=0.047927,      # 需要时再取消注释
                # lrf=0.059040,
                # momentum=0.742833,
                # weight_decay=0.000453,
                seed=42,
                close_mosaic=10,
                resume=False,
                project="can",
                name=exp_name,
                single_cls=False,
                cache=False,
            )
        except Exception as e:
            print(f"❌ 任务 {yaml_name} 训练出错: {e}")
        finally:
            print(f"\n正在清理任务 {yaml_name} 的资源...")
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

        print(f"✅ 任务 {yaml_name} 训练流程结束！")

    print("\n🎉 所有指定任务已全部结束。")
