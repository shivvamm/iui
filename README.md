# UI Component Detector

AI-powered system that analyzes UI screenshots and identifies UI components using Claude's vision capabilities.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Frontend (React + Vite + Tailwind)                         │
│  - Chat interface with image upload                         │
│  - Results: Table ↔ JSON toggle                             │
│  - localStorage persistence                                 │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  Backend (FastAPI + Python)                                 │
│  POST /detect - Analyze screenshot                          │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  Claude API (claude-sonnet-4-5 + structured outputs)        │
│  Returns validated JSON with UI elements                    │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set API key
export ANTHROPIC_API_KEY=your-api-key-here

# Run server
uvicorn main:app --reload --port 8000
```

### 2. Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Run dev server
npm run dev
```

### 3. Open App

Visit http://localhost:5173

## API Endpoint

### POST /detect

**Request:**
```json
{
  "image": "data:image/png;base64,..."
}
```

**Response:**
```json
{
  "elements": [
    {
      "type": "button",
      "description": "Primary blue CTA button with 'Submit' text",
      "confidence": 0.95,
      "region": "bottom-center",
      "bounds": {
        "x": 0.35,
        "y": 0.85,
        "width": 0.3,
        "height": 0.08
      }
    }
  ],
  "summary": "A login form with email/password inputs and submit button"
}
```

## Tech Stack

- **Backend**: FastAPI, Anthropic Python SDK, Pydantic
- **Frontend**: React 18, Vite, Tailwind CSS, TypeScript
- **AI**: Claude claude-sonnet-4-5 with Structured Outputs

## Why This Approach?

1. **Claude for semantic understanding** - Excellent at identifying UI component types and purposes
2. **Structured outputs** - Guaranteed JSON schema compliance using Pydantic
3. **Normalized coordinates (0-1)** - Approximate bounds that work across image sizes
4. **Single chat persistence** - localStorage for simplicity, no database needed

## Limitations

- Bounding box coordinates are approximate (LLMs aren't trained for precise localization)
- For production-grade bounding boxes, consider hybrid approach with OmniParser/YOLO

## License

MIT
