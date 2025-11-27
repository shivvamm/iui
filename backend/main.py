import os
import sys
import io
import base64
import json
from typing import Optional, List
from io import BytesIO

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont
import torch
import numpy as np
import cv2
import easyocr

# Load .env file
load_dotenv()

app = FastAPI(title="UI Component Detector with OmniParser")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174", "http://127.0.0.1:5173", "http://127.0.0.1:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for response validation
class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float

class UIElement(BaseModel):
    type: str
    description: str
    confidence: float
    region: str
    bounds: Optional[BoundingBox] = None

class DetectionResult(BaseModel):
    elements: list[UIElement]
    summary: str
    annotated_image: Optional[str] = None

# Request model
class DetectRequest(BaseModel):
    image: str

# OpenAI client for semantic enrichment
client = OpenAI()

# OmniParser components (loaded lazily)
omniparser_components = {
    "yolo_model": None,
    "caption_model": None,
    "caption_processor": None,
    "ocr_reader": None,
    "device": None
}

OMNIPARSER_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "OmniParser")

def load_omniparser_models():
    """Load OmniParser models lazily."""
    if omniparser_components["yolo_model"] is None:
        print("Loading OmniParser models...")

        # Determine device
        if torch.cuda.is_available():
            device = 'cuda'
        elif torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'

        omniparser_components["device"] = device
        print(f"Using device: {device}")

        # Paths to model weights
        weights_dir = os.path.join(OMNIPARSER_PATH, "weights")
        som_model_path = os.path.join(weights_dir, "icon_detect", "model.pt")
        caption_model_path = os.path.join(weights_dir, "icon_caption_florence")

        # Load YOLO model
        from ultralytics import YOLO
        omniparser_components["yolo_model"] = YOLO(som_model_path)
        print("YOLO model loaded!")

        # Load Florence-2 for captioning
        from transformers import AutoProcessor, AutoModelForCausalLM
        omniparser_components["caption_processor"] = AutoProcessor.from_pretrained(
            "microsoft/Florence-2-base", trust_remote_code=True
        )
        if device == 'cpu':
            omniparser_components["caption_model"] = AutoModelForCausalLM.from_pretrained(
                caption_model_path,
                torch_dtype=torch.float32,
                trust_remote_code=True,
                attn_implementation="eager"
            )
        else:
            omniparser_components["caption_model"] = AutoModelForCausalLM.from_pretrained(
                caption_model_path,
                torch_dtype=torch.float16,
                trust_remote_code=True,
                attn_implementation="eager"
            ).to(device)
        print("Florence-2 caption model loaded!")

        # Initialize EasyOCR
        omniparser_components["ocr_reader"] = easyocr.Reader(['en'])
        print("EasyOCR reader loaded!")

        print("All OmniParser models loaded successfully!")

    return omniparser_components

def get_region_from_coords(x: float, y: float, width: float, height: float) -> str:
    """Determine the region based on normalized coordinates."""
    center_x = x + width / 2
    center_y = y + height / 2

    if center_x < 0.33:
        h_pos = "left"
    elif center_x < 0.66:
        h_pos = "center"
    else:
        h_pos = "right"

    if center_y < 0.33:
        v_pos = "top"
    elif center_y < 0.66:
        v_pos = "middle"
    else:
        v_pos = "bottom"

    if v_pos == "middle" and h_pos == "center":
        return "center"
    elif v_pos == "middle":
        return f"middle-{h_pos}"
    else:
        return f"{v_pos}-{h_pos}"

def run_ocr(image: Image.Image, reader) -> tuple:
    """Run OCR on the image using EasyOCR."""
    image_np = np.array(image.convert('RGB'))
    results = reader.readtext(image_np, text_threshold=0.8)

    texts = []
    bboxes = []
    for result in results:
        box, text, conf = result
        # Convert to xyxy format
        x1, y1 = int(box[0][0]), int(box[0][1])
        x2, y2 = int(box[2][0]), int(box[2][1])
        bboxes.append([x1, y1, x2, y2])
        texts.append(text)

    return texts, bboxes

def run_yolo_detection(image: Image.Image, model, threshold: float = 0.03) -> tuple:
    """Run YOLO detection on the image."""
    results = model.predict(source=image, conf=threshold, iou=0.1)

    boxes = results[0].boxes.xyxy.cpu().numpy()
    confidences = results[0].boxes.conf.cpu().numpy()

    return boxes, confidences

def caption_icons(image: Image.Image, boxes: np.ndarray, model, processor, device: str, batch_size: int = 32) -> list:
    """Generate captions for detected icons using Florence-2."""
    image_np = np.array(image.convert('RGB'))
    h, w = image_np.shape[:2]

    captions = []
    cropped_images = []

    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 > x1 and y2 > y1:
            cropped = image_np[y1:y2, x1:x2]
            cropped = cv2.resize(cropped, (64, 64))
            cropped_images.append(Image.fromarray(cropped))

    if not cropped_images:
        return []

    # Process one image at a time to avoid batch issues with Florence-2
    prompt = "<CAPTION>"

    for cropped_img in cropped_images:
        try:
            inputs = processor(
                images=cropped_img,
                text=prompt,
                return_tensors="pt"
            )

            # Move to device
            if device != 'cpu':
                inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
                if 'pixel_values' in inputs:
                    inputs['pixel_values'] = inputs['pixel_values'].to(torch.float16)

            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=20,
                    num_beams=1
                )

            caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            captions.append(caption.strip())
        except Exception as e:
            print(f"Caption error: {e}")
            captions.append("icon")

    return captions

def draw_annotated_image(image: Image.Image, elements: list) -> str:
    """Draw bounding boxes with labels on the image."""
    image = image.convert('RGB')
    draw = ImageDraw.Draw(image)
    w, h = image.size

    # Try to load a font
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", max(12, int(h/40)))
    except:
        font = ImageFont.load_default()

    colors = [
        (255, 107, 107), (78, 205, 196), (69, 183, 209),
        (150, 206, 180), (255, 234, 167), (221, 160, 221),
        (255, 140, 0), (152, 216, 200), (247, 220, 111)
    ]

    for i, el in enumerate(elements):
        color = colors[i % len(colors)]
        bbox = el.get("bbox", [0, 0, 0, 0])

        # Convert normalized to pixel coordinates
        x1 = int(bbox[0] * w)
        y1 = int(bbox[1] * h)
        x2 = int(bbox[2] * w)
        y2 = int(bbox[3] * h)

        # Draw rectangle
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        # Draw label
        label = f"{i}: {el.get('type', 'elem')}"
        bbox_text = draw.textbbox((x1, y1-15), label, font=font)
        draw.rectangle([bbox_text[0]-2, bbox_text[1]-2, bbox_text[2]+2, bbox_text[3]+2], fill=color)
        draw.text((x1, y1-15), label, fill=(255, 255, 255), font=font)

    # Convert to base64
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"

def parse_with_omniparser(image_base64: str) -> tuple:
    """Parse image using OmniParser components."""
    components = load_omniparser_models()

    # Decode base64 image
    if image_base64.startswith("data:"):
        _, base64_data = image_base64.split(",", 1)
    else:
        base64_data = image_base64

    image_bytes = base64.b64decode(base64_data)
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    w, h = image.size

    print(f"Image size: {w}x{h}")

    # Run OCR
    print("Running OCR...")
    ocr_texts, ocr_bboxes = run_ocr(image, components["ocr_reader"])
    print(f"OCR found {len(ocr_texts)} text regions")

    # Run YOLO detection
    print("Running YOLO detection...")
    yolo_boxes, yolo_confs = run_yolo_detection(image, components["yolo_model"])
    print(f"YOLO found {len(yolo_boxes)} icons")

    # Combine results
    parsed_elements = []

    # Add OCR text elements
    for i, (text, bbox) in enumerate(zip(ocr_texts, ocr_bboxes)):
        x1, y1, x2, y2 = bbox
        parsed_elements.append({
            "type": "text",
            "content": text,
            "bbox": [float(x1/w), float(y1/h), float(x2/w), float(y2/h)],  # Normalized
            "confidence": 0.9
        })

    # Generate captions for icons (skip caption generation due to model issues, use GPT-4o instead)
    print("Adding icon elements...")
    if len(yolo_boxes) > 0:
        for i, (box, conf) in enumerate(zip(yolo_boxes, yolo_confs)):
            x1, y1, x2, y2 = box
            parsed_elements.append({
                "type": "icon",
                "content": "UI element",
                "bbox": [float(x1/w), float(y1/h), float(x2/w), float(y2/h)],  # Normalized
                "confidence": float(conf)
            })

    # Draw annotated image
    annotated_image = draw_annotated_image(image, parsed_elements)

    return annotated_image, parsed_elements

def enrich_with_gpt4(elements_data: list, image_base64: str) -> tuple:
    """Use GPT-4o to semantically categorize and describe the detected elements."""

    elements_summary = json.dumps([{
        "id": i,
        "type": el.get("type", "unknown"),
        "content": el.get("content", ""),
        "bbox": el.get("bbox", [])
    } for i, el in enumerate(elements_data)], indent=2)

    prompt = f"""Analyze this UI screenshot. I have detected the following elements with their bounding boxes:

{elements_summary}

For each detected element, provide:
1. A more specific UI type (button, input, card, navbar, sidebar, icon, badge, text-block, image, modal, dropdown, checkbox, radio, slider, switch, tab, header, footer, menu, search-bar, logo, link, container, form, table, etc.)
2. A brief description of what the element is/does
3. Your confidence (0.0-1.0) that this classification is correct

Also provide a brief summary of the overall UI structure.

Return JSON with this exact structure:
{{
    "enriched_elements": [
        {{
            "id": 0,
            "type": "button",
            "description": "Primary action button",
            "confidence": 0.95
        }}
    ],
    "summary": "A form interface with input fields and action buttons"
}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_base64}}
                    ]
                }
            ],
            response_format={"type": "json_object"},
            max_tokens=4096
        )

        result = json.loads(response.choices[0].message.content)
        return result.get("enriched_elements", []), result.get("summary", "UI screenshot analyzed")
    except Exception as e:
        print(f"GPT-4o enrichment error: {e}")
        return [], "UI elements detected by OmniParser"

@app.post("/detect", response_model=DetectionResult)
async def detect_ui_elements(request: DetectRequest):
    try:
        image_data = request.image

        # Parse with OmniParser
        print("Running OmniParser detection...")
        annotated_img, parsed_elements = parse_with_omniparser(image_data)
        print(f"Detected {len(parsed_elements)} elements")

        # Enrich with GPT-4o
        print("Enriching with GPT-4o...")
        enriched_elements, summary = enrich_with_gpt4(parsed_elements, image_data)

        # Combine results
        elements = []
        for i, el in enumerate(parsed_elements):
            bbox = el.get("bbox", [0, 0, 0, 0])
            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1

            enriched = next((e for e in enriched_elements if e.get("id") == i), None)

            if enriched:
                element_type = enriched.get("type", el.get("type", "unknown"))
                description = enriched.get("description", el.get("content", ""))
                confidence = enriched.get("confidence", el.get("confidence", 0.8))
            else:
                element_type = el.get("type", "unknown")
                description = el.get("content", "") or f"Detected {element_type}"
                confidence = el.get("confidence", 0.8)

            region = get_region_from_coords(x1, y1, width, height)

            elements.append(UIElement(
                type=element_type,
                description=description,
                confidence=confidence,
                region=region,
                bounds=BoundingBox(x=x1, y=y1, width=width, height=height)
            ))

        return DetectionResult(
            elements=elements,
            summary=summary,
            annotated_image=annotated_img
        )

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "ok", "models_loaded": omniparser_components["yolo_model"] is not None}

@app.post("/preload")
async def preload_models():
    """Preload models to speed up first detection."""
    try:
        load_omniparser_models()
        return {"status": "models loaded"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load models: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
