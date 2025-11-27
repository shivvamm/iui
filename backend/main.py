from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
import base64
import json
import os

# Load .env file
load_dotenv()

app = FastAPI(title="UI Component Detector")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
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

# OpenAI client
client = OpenAI()

# Color palette for different component types
COLORS = {
    "button": "#FF6B6B",
    "card": "#4ECDC4",
    "input": "#45B7D1",
    "navbar": "#96CEB4",
    "sidebar": "#FFEAA7",
    "icon": "#DDA0DD",
    "badge": "#FF8C00",
    "text-block": "#98D8C8",
    "image": "#F7DC6F",
    "modal": "#BB8FCE",
    "dropdown": "#85C1E9",
    "checkbox": "#F8B500",
    "radio": "#00CED1",
    "slider": "#FF69B4",
    "switch": "#32CD32",
    "tab": "#FF7F50",
    "header": "#6495ED",
    "footer": "#20B2AA",
    "menu": "#FFB6C1",
    "search-bar": "#87CEEB",
    "logo": "#FFA07A",
    "link": "#00BFFF",
    "container": "#D3D3D3",
    "form": "#E6E6FA",
    "table": "#B0C4DE",
}

DEFAULT_COLOR = "#FF6B6B"

def get_color(component_type: str) -> str:
    """Get color for a component type."""
    return COLORS.get(component_type.lower(), DEFAULT_COLOR)

def hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple:
    """Convert hex color to RGBA tuple."""
    hex_color = hex_color.lstrip('#')
    r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return (r, g, b, alpha)

def draw_bounding_boxes(image_data: str, elements: list[UIElement]) -> str:
    """Draw bounding boxes on image and return as base64."""

    # Decode base64 image
    if image_data.startswith("data:"):
        header, base64_data = image_data.split(",", 1)
    else:
        base64_data = image_data
        header = "data:image/png;base64"

    image_bytes = base64.b64decode(base64_data)
    image = Image.open(BytesIO(image_bytes)).convert("RGBA")

    # Create overlay for semi-transparent boxes
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Get image dimensions
    img_width, img_height = image.size

    # Try to load a font, fall back to default if not available
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except:
        font = ImageFont.load_default()

    # Draw each bounding box
    for i, element in enumerate(elements):
        if element.bounds is None:
            continue

        bounds = element.bounds
        color = get_color(element.type)
        rgba_fill = hex_to_rgba(color, 40)  # Semi-transparent fill
        rgba_outline = hex_to_rgba(color, 255)  # Solid outline

        # Convert normalized coordinates to pixels
        x1 = int(bounds.x * img_width)
        y1 = int(bounds.y * img_height)
        x2 = int((bounds.x + bounds.width) * img_width)
        y2 = int((bounds.y + bounds.height) * img_height)

        # Clamp to image bounds
        x1 = max(0, min(x1, img_width - 1))
        y1 = max(0, min(y1, img_height - 1))
        x2 = max(0, min(x2, img_width))
        y2 = max(0, min(y2, img_height))

        # Draw semi-transparent rectangle
        draw.rectangle([x1, y1, x2, y2], fill=rgba_fill, outline=rgba_outline, width=2)

        # Draw label background and text
        label = f"{element.type} ({element.confidence:.0%})"
        bbox = draw.textbbox((x1, y1), label, font=font)
        label_width = bbox[2] - bbox[0]
        label_height = bbox[3] - bbox[1]

        # Position label above the box if possible
        label_y = y1 - label_height - 4
        if label_y < 0:
            label_y = y1 + 2

        # Draw label background
        draw.rectangle(
            [x1, label_y, x1 + label_width + 6, label_y + label_height + 4],
            fill=hex_to_rgba(color, 220)
        )

        # Draw label text
        draw.text((x1 + 3, label_y + 2), label, fill=(255, 255, 255, 255), font=font)

    # Composite overlay onto original image
    result = Image.alpha_composite(image, overlay)

    # Convert back to RGB for JPEG compatibility
    result_rgb = result.convert("RGB")

    # Encode to base64
    buffer = BytesIO()
    result_rgb.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return f"data:image/png;base64,{encoded}"

# JSON Schema for structured output
OUTPUT_SCHEMA = {
    "name": "ui_detection",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "elements": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string"},
                        "description": {"type": "string"},
                        "confidence": {"type": "number"},
                        "region": {"type": "string"},
                        "bounds": {
                            "type": "object",
                            "properties": {
                                "x": {"type": "number"},
                                "y": {"type": "number"},
                                "width": {"type": "number"},
                                "height": {"type": "number"}
                            },
                            "required": ["x", "y", "width", "height"],
                            "additionalProperties": False
                        }
                    },
                    "required": ["type", "description", "confidence", "region", "bounds"],
                    "additionalProperties": False
                }
            },
            "summary": {"type": "string"}
        },
        "required": ["elements", "summary"],
        "additionalProperties": False
    }
}

SYSTEM_PROMPT = """You are an expert UI/UX analyst. Analyze the screenshot and identify ALL UI components.

For each component, provide:
1. type: The component type (button, card, input, navbar, sidebar, icon, badge, text-block, image, modal, dropdown, checkbox, radio, slider, switch, tab, accordion, breadcrumb, pagination, avatar, tooltip, alert, progress-bar, table, form, header, footer, menu, search-bar, logo, link, divider, container, grid, list)

2. description: A brief description of the component's appearance and purpose

3. confidence: Your confidence score from 0.0 to 1.0

4. region: The approximate region (top-left, top-center, top-right, middle-left, center, middle-right, bottom-left, bottom-center, bottom-right)

5. bounds: Normalized coordinates (0-1 range):
   - x: left edge position (0=left, 1=right)
   - y: top edge position (0=top, 1=bottom)
   - width: component width as fraction of image width
   - height: component height as fraction of image height

Be thorough - identify ALL visible components including nested ones.
Provide a summary of the overall UI structure."""

@app.post("/detect", response_model=DetectionResult)
async def detect_ui_elements(request: DetectRequest):
    try:
        # Get image data (already includes data:image/xxx;base64, prefix from frontend)
        image_data = request.image

        # Call OpenAI GPT-4o with vision and structured output
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Analyze this UI screenshot and identify all UI components."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_data
                            }
                        }
                    ]
                }
            ],
            response_format={
                "type": "json_schema",
                "json_schema": OUTPUT_SCHEMA
            },
            max_tokens=4096
        )

        # Parse the JSON response
        result_json = json.loads(response.choices[0].message.content)

        # Create list of UIElement objects
        elements = [UIElement(**el) for el in result_json["elements"]]

        # Draw bounding boxes on the image
        annotated_image = draw_bounding_boxes(image_data, elements)

        return DetectionResult(
            elements=elements,
            summary=result_json["summary"],
            annotated_image=annotated_image
        )

    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to parse response as JSON: {str(e)}")
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
