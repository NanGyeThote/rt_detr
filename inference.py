import torch
import torchvision.transforms as T
from PIL import Image
import sys

# Ensure Python can find the 'src' module in the official repo
sys.path.append('.') 
from src.core import YAMLConfig

def run_inference():
    # 1. Setup config and load weights
    config_path = "configs/rtdetrv2/rtdetrv2_r34vd_120e_coco.yml"
    weight_path = "rtdetrv2_r34vd_120e_coco_ema.pth" # Ensure this path is correct
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device}...")

    # YAMLConfig handles building the architecture
    cfg = YAMLConfig(config_path, resume=weight_path)
    
    # EXPLICITLY LOAD WEIGHTS
    checkpoint = torch.load(weight_path, map_location=device)
    state = checkpoint.get('ema', {}).get('module', checkpoint.get('model'))
    cfg.model.load_state_dict(state)

    # Set to eval mode and move to device
    model = cfg.model.eval().to(device)
    postprocessor = cfg.postprocessor.eval().to(device)

    # 2. Load and preprocess image
    image_path = "image.png" # Replace with your image
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    
    # RT-DETR postprocessor needs the original image size to scale bounding boxes correctly
    orig_target_sizes = torch.tensor([[w, h]]).to(device)

    # Standard preprocessing for RT-DETR
    transform = T.Compose([
        T.Resize((640, 640)),
        T.ToTensor(),
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)

    # 3. Run Inference
    print("Running inference...")
    with torch.no_grad():
        outputs = model(image_tensor)
        # The postprocessor maps the raw transformer outputs to final bounding boxes
        results = postprocessor(outputs, orig_target_sizes)

    # 4. Extract and filter results
    pred = results[0] # Get the dictionary for the first image
    
    # Extract tensors using the keys
    labels = pred['labels']
    boxes = pred['boxes']
    scores = pred['scores']

    confidence_threshold = 0.5
    print("\n--- Detections ---")
    for label, box, score in zip(labels, boxes, scores):
        if score > confidence_threshold:
            print(f"Class ID: {label.item()} | Score: {score.item():.4f} | Box: {box.tolist()}")

if __name__ == "__main__":
    run_inference()