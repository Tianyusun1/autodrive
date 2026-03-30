import gradio as gr
from ultralytics import YOLO
import cv2
import os
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# ==========================================
# 1. Model Paths Configuration (English Keys)
# ==========================================
MODEL_DIRS = {
    "Main Model (YOLOv8s-P2Head)": "/home/610-sty/money/autodrive/runs/bdd100k_Ours_P2Head",
    "Baseline (YOLOv8s)": "/home/610-sty/money/autodrive/runs/bdd100k_v8s_run1",
    "Compare (YOLOv5s)": "/home/610-sty/money/autodrive/runs/bdd100k_yolov5s_compare"
}

FASTER_RCNN_WEIGHT = "/home/610-sty/money/autodrive/runs/bdd100k_faster_rcnn/faster_rcnn_epoch_20.pth"
CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]

loaded_models = {}

# ==========================================
# 2. Faster R-CNN Loader & Inference
# ==========================================
def load_faster_rcnn():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 11) 
    
    if os.path.exists(FASTER_RCNN_WEIGHT):
        model.load_state_dict(torch.load(FASTER_RCNN_WEIGHT, map_location=device))
        model.to(device)
        model.eval()
        return model, device
    else:
        return None, device

def predict_faster_rcnn(model, device, img, conf_threshold):
    img_tensor = torchvision.transforms.functional.to_tensor(img).unsqueeze(0).to(device)
    with torch.no_grad():
        prediction = model(img_tensor)[0]
    
    annotated_img = img.copy()
    boxes = prediction['boxes'].cpu().numpy()
    labels = prediction['labels'].cpu().numpy()
    scores = prediction['scores'].cpu().numpy()
    
    for i in range(len(boxes)):
        if scores[i] >= conf_threshold:
            xmin, ymin, xmax, ymax = map(int, boxes[i])
            class_id = labels[i] - 1 
            if 0 <= class_id < len(CLASSES):
                class_name = CLASSES[class_id]
                conf = scores[i]
                cv2.rectangle(annotated_img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                label_text = f"{class_name} {conf:.2f}"
                cv2.putText(annotated_img, label_text, (xmin, ymin - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
    return annotated_img

# ==========================================
# 3. Predict Router
# ==========================================
def predict_image(model_name, img, conf_threshold, iou_threshold):
    if img is None:
        return None
    
    if model_name == "Traditional (Faster R-CNN)":
        if model_name not in loaded_models:
            model, device = load_faster_rcnn()
            if model is None:
                return cv2.putText(img.copy(), "Weights not found!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            loaded_models[model_name] = (model, device)
        model, device = loaded_models[model_name]
        return predict_faster_rcnn(model, device, img, conf_threshold)

    weight_path = os.path.join(MODEL_DIRS[model_name], "weights", "best.pt")
    if not os.path.exists(weight_path):
        return cv2.putText(img.copy(), "Weights not found! Training?", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    if model_name not in loaded_models:
        loaded_models[model_name] = YOLO(weight_path)
    
    model = loaded_models[model_name]
    results = model.predict(source=img, conf=conf_threshold, iou=iou_threshold, show=False, save=False)
    annotated_img = results[0].plot()
    return cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

# ==========================================
# 4. CSV Metrics Plotting
# ==========================================
def plot_metrics(selected_models, metric):
    fig, ax = plt.subplots(figsize=(10, 6))
    has_data = False
    
    for model_name in selected_models:
        if "Faster" in model_name:
            continue 
            
        csv_path = os.path.join(MODEL_DIRS[model_name], "results.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            df.columns = df.columns.str.strip()
            if metric in df.columns:
                ax.plot(df['epoch'], df[metric], label=model_name, linewidth=2.5, marker='o', markersize=4)
                has_data = True
                
    if has_data:
        ax.set_title(f"Training Metrics: {metric}", fontsize=16, fontweight='bold')
        ax.set_xlabel("Epoch", fontsize=14)
        ax.set_ylabel(metric, fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.7)
    else:
        ax.text(0.5, 0.5, "No CSV data found. Wait for Epoch 1 to finish.", ha='center', va='center', fontsize=15, transform=ax.transAxes)
    plt.tight_layout()
    return fig

# ==========================================
# 5. Gradio UI
# ==========================================
ALL_MODELS = list(MODEL_DIRS.keys()) + ["Traditional (Faster R-CNN)"]

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Autonomous Driving Object Detection")
    
    with gr.Tab("Real-time Inference"):
        with gr.Row():
            with gr.Column(scale=1):
                model_selector = gr.Dropdown(choices=ALL_MODELS, value=ALL_MODELS[0], label="Select Model")
                input_image = gr.Image(label="Upload Dashcam Image", type="numpy")
                with gr.Accordion("Advanced Parameters", open=False):
                    conf_slider = gr.Slider(minimum=0.05, maximum=0.95, value=0.25, step=0.05, label="Confidence Threshold")
                    iou_slider = gr.Slider(minimum=0.05, maximum=0.95, value=0.45, step=0.05, label="IoU Threshold (NMS)")
                submit_btn = gr.Button("Run Detection", variant="primary")
                
            with gr.Column(scale=2):
                output_image = gr.Image(label="Detection Result", type="numpy")

        submit_btn.click(fn=predict_image, inputs=[model_selector, input_image, conf_slider, iou_slider], outputs=output_image)

    with gr.Tab("Training Analysis"):
        gr.Markdown("*Note: Faster R-CNN uses custom PyTorch loop, no standard CSV generated for this plot.*")
        with gr.Row():
            with gr.Column(scale=1):
                compare_models = gr.CheckboxGroup(choices=list(MODEL_DIRS.keys()), value=[list(MODEL_DIRS.keys())[0]], label="Select Models to Compare")
                metric_selector = gr.Dropdown(choices=["metrics/mAP50(B)", "metrics/mAP50-95(B)", "train/box_loss", "val/cls_loss"], value="metrics/mAP50(B)", label="Metric")
                plot_btn = gr.Button("Generate Plot", variant="primary")
            with gr.Column(scale=3):
                metrics_plot = gr.Plot(label="Training Curves")
                
        plot_btn.click(fn=plot_metrics, inputs=[compare_models, metric_selector], outputs=metrics_plot)

if __name__ == "__main__":
    # Removed share=True to avoid frpc download timeout
    demo.launch(server_name="0.0.0.0", server_port=7860)