from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv
from openai import OpenAI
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

# Request model
class DetectRequest(BaseModel):
    image: str

# OpenAI client
client = OpenAI()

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
        return DetectionResult(**result_json)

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
