'''
Convolutional Neural Network (CNN): 
- It is a class of deep neural networks commonly used for analyzing visual data. 
-  It automatically learns hierarchical feature representations from raw pixel data, making it highly effective for tasks like image classification, object detection, and segmentation.


Few keywords to know:
R-CNN : Region-based Convolutional Neural Network, used for object detection tasks.
ResNet50 : Residual Network with 50 layers, used for image classification tasks.
FPN : Feature Pyramid Network, used for multi-scale feature extraction in object detection tasks.
YOLO : You Only Look Once, a real-time object detection system.
'''

from pathlib import Path
import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import(
    FasterRCNN_ResNet50_FPN_V2_Weights, 
    fasterrcnn_resnet50_fpn_v2 
)

# FasterRCNN_ResNet50_FPN_V2_Weights : Pre-trained weights for Faster R-CNN with ResNet50 and FPN
# fasterrcnn_resnet50_fpn_v2 : Faster R-CNN model with ResNet50 and FPN architecture

# step 1 : local checkpoint
CKPT_PATH = Path("detector_weights.pth") # pth : PyTorch model checkpoint file containing the trained weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Use GPU if available, otherwise use CPU
print(f"Using device: {device}")

# step 2 : Load Faster R-CNN and Cache/restore local weights
weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT # COCO_V1 pre-trained weights for Faster R-CNN with ResNet50 and FPN
# COCO : Common Objects in Context, a large-scale dataset for object detection, segmentation, and captioning tasks.
model = fasterrcnn_resnet50_fpn_v2(weights=weights).to(device) # Load Faster R-CNN model with pre-trained weights
if CKPT_PATH.exists():
    # restore local checkpoint if available
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device)) # Load local checkpoint if available
else:
    # persist pre-trained weights to local checkpoint
    torch.save(model.state_dict(), CKPT_PATH)

# step 3 : Set model to evaluation mode
model.eval() # Set the model to evaluation mode for inference
preprocess = weights.transforms() # Preprocessing transformations for the input image
Categories = weights.meta["categories"] # List of object categories in the COCO dataset


# step 4 : Define a function to perform object detection on an uploaded image
def detect_image(image_path:str,
                 out_path:str="detected.png", score_thresh:float=0.6):
    # open the image and convert it to 3-channel RGB format
    img = Image.open(image_path).convert("RGB") # Open the image and convert it to RGB format

    # PIL : Python Imaging Library, used for opening and manipulating images
    # convert PIL image to normalized tensor using the preprocessing transformations
    x = preprocess(img).to(device) # Move the preprocessed image tensor to the appropriate device (CPU or GPU)

    # Disable gradient tracking to save memory and speed up inference
    with torch.no_grad():
        # Perform object detection on the input image
        pred = model([x])[0] # Get predictions for the input image

    # Draw bounding boxes and labels on the image for detected objects above the score threshold
    draw = ImageDraw.Draw(img)
    hits = [] # Initialize a list to store detected object information

    # iterate over detected objects and draw bounding boxes and labels for those above the score threshold
    for box, label_id, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
        s = float(score.item())
        if s < score_thresh:
            continue
        x1,y1,x2,y2 =[ float(v) for v in box.tolist()] # returns the coordinates of the bounding box as floats
        name = Categories[int(label_id.item())] # Get the category name for the detected object
        hits.append(
            (
                name,
                round(s, 3),
                [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            )
        )

        # Draw bounding box and label directly onto the image copy
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1, max(0.0, y1 - 14)), f"{name} {s:.2f}", fill="red")

    # Save annotated image to disk and return structured detections
    img.save(out_path)
    return hits

if __name__ == "__main__":
    # detection = detect_image("simple.jpg")
    detection = detect_image("image.png")
    print(detection)