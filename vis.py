import torch
import torchvision.transforms as T
from PIL import Image
import sys
import numpy as np
import supervision as sv

# Ensure Python can find the 'src' module in the official repo
sys.path.append('.') 
from src.core import YAMLConfig

# Standard COCO 80 Classes
COCO_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus',
    6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant',
    11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat',
    16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear',
    22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag',
    27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard',
    32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove',
    36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
    40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl',
    46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli',
    51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake',
    56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table',
    61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard',
    67: 'cell phone', 68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink',
    72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors',
    77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'
}

def run_inference():
    # 1. Setup config and load weights
    config_path = "configs/rtdetrv2/rtdetrv2_r34vd_120e_coco.yml"
    weight_path = "rtdetrv2_r34vd_120e_coco_ema.pth"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device}...")

    cfg = YAMLConfig(config_path, resume=weight_path)
    
    # Load actual trained weights (Fixed from previous issues)
    checkpoint = torch.load(weight_path, map_location=device)
    state = checkpoint.get('ema', {}).get('module', checkpoint.get('model'))
    cfg.model.load_state_dict(state)

    model = cfg.model.eval().to(device)
    postprocessor = cfg.postprocessor.eval().to(device)

    # 2. Load and preprocess image
    image_path = "image.png" 
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    
    orig_target_sizes = torch.tensor([[w, h]]).to(device)

    transform = T.Compose([
        T.Resize((640, 640)),
        T.ToTensor(),
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)

    # 3. Run Inference
    print("Running inference...")
    with torch.no_grad():
        outputs = model(image_tensor)
        results = postprocessor(outputs, orig_target_sizes)

    # 4. Extract results and move to CPU / Numpy for Supervision
    pred = results[0] 
    labels = pred['labels'].cpu().numpy()
    boxes = pred['boxes'].cpu().numpy()
    scores = pred['scores'].cpu().numpy()

    print("\n--- Detections ---")
    
    # 5. SUPERVISION VISUALIZATION
    # Load data into Supervision's Detections object
    detections = sv.Detections(
        xyxy=boxes,
        confidence=scores,
        class_id=labels
    )
    
    # Filter detections below your confidence threshold in one line
    confidence_threshold = 0.5
    detections = detections[detections.confidence > confidence_threshold]

    if len(detections) == 0:
        print("No objects detected above the confidence threshold.")
        return

    # Create format strings for the labels (e.g., "person 0.95")
    custom_labels = [
        f"{COCO_CLASSES.get(class_id, f'Class {class_id}')} {confidence:.2f}"
        for class_id, confidence in zip(detections.class_id, detections.confidence)
    ]
    
    # Print to console
    for label, coords in zip(custom_labels, detections.xyxy):
        print(f"{label} | Box: {coords.tolist()}")

    # Initialize Annotators
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator(text_position=sv.Position.TOP_LEFT)

    # Convert PIL Image to Numpy array for drawing
    image_np = np.array(image)

    # Apply Annotations
    annotated_image = box_annotator.annotate(scene=image_np, detections=detections)
    annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections, labels=custom_labels)

    # Convert back to PIL to save easily
    output_filename = "result_visualized.png"
    Image.fromarray(annotated_image).save(output_filename)
    
    print(f"\nSuccess! Saved visualized image to: {output_filename}")

if __name__ == "__main__":
    run_inference()