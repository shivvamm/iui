import { useState, useEffect, useRef } from 'react'

// Types
interface BoundingBox {
  x: number
  y: number
  width: number
  height: number
}

interface UIElement {
  type: string
  description: string
  confidence: number
  region: string
  bounds?: BoundingBox
}

interface DetectionResult {
  elements: UIElement[]
  summary: string
  annotated_image?: string
}

interface Message {
  id: string
  type: 'user' | 'assistant'
  content?: string
  imageData?: string
  result?: DetectionResult
  timestamp: number
}

// Storage key
const STORAGE_KEY = 'ui-detector-chat'

// API URL
const API_URL = 'http://localhost:8000'

function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [isLoading, setIsLoading] = useState(false)
  const [dragActive, setDragActive] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const messagesEndRef = useRef<HTMLDivElement>(null)

  // Load messages from localStorage on mount
  useEffect(() => {
    const saved = localStorage.getItem(STORAGE_KEY)
    if (saved) {
      try {
        setMessages(JSON.parse(saved))
      } catch {
        console.error('Failed to parse saved messages')
      }
    }
  }, [])

  // Save messages to localStorage (without large image data to avoid quota issues)
  useEffect(() => {
    if (messages.length > 0) {
      try {
        // Strip out large image data before saving
        const messagesToSave = messages.map(msg => ({
          ...msg,
          imageData: undefined, // Don't save uploaded images
          result: msg.result ? {
            ...msg.result,
            annotated_image: undefined // Don't save annotated images
          } : undefined
        }))
        localStorage.setItem(STORAGE_KEY, JSON.stringify(messagesToSave))
      } catch (e) {
        console.warn('Failed to save to localStorage:', e)
        // Clear storage if quota exceeded
        localStorage.removeItem(STORAGE_KEY)
      }
    }
  }, [messages])

  // Scroll to bottom on new messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const handleFile = async (file: File) => {
    if (!file.type.startsWith('image/')) {
      alert('Please upload an image file')
      return
    }

    // Convert to base64
    const reader = new FileReader()
    reader.onload = async (e) => {
      const base64 = e.target?.result as string

      // Add user message with image
      const userMessage: Message = {
        id: crypto.randomUUID(),
        type: 'user',
        imageData: base64,
        timestamp: Date.now(),
      }
      setMessages(prev => [...prev, userMessage])
      setIsLoading(true)

      try {
        const response = await fetch(`${API_URL}/detect`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: base64 }),
        })

        if (!response.ok) {
          throw new Error(`API error: ${response.status}`)
        }

        const result: DetectionResult = await response.json()

        // Add assistant message with result
        const assistantMessage: Message = {
          id: crypto.randomUUID(),
          type: 'assistant',
          result,
          timestamp: Date.now(),
        }
        setMessages(prev => [...prev, assistantMessage])
      } catch (error) {
        const errorMessage: Message = {
          id: crypto.randomUUID(),
          type: 'assistant',
          content: `Error: ${error instanceof Error ? error.message : 'Failed to analyze image'}`,
          timestamp: Date.now(),
        }
        setMessages(prev => [...prev, errorMessage])
      } finally {
        setIsLoading(false)
      }
    }
    reader.readAsDataURL(file)
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragActive(false)
    const file = e.dataTransfer.files[0]
    if (file) handleFile(file)
  }

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault()
    setDragActive(e.type === 'dragenter' || e.type === 'dragover')
  }

  const clearChat = () => {
    setMessages([])
    localStorage.removeItem(STORAGE_KEY)
  }

  return (
    <div className="h-screen flex flex-col">
      {/* Header */}
      <header className="bg-gray-800 border-b border-gray-700 px-4 py-3 flex items-center justify-between">
        <h1 className="text-xl font-semibold">UI Component Detector</h1>
        <button
          onClick={clearChat}
          className="text-sm text-gray-400 hover:text-white transition-colors"
        >
          Clear Chat
        </button>
      </header>

      {/* Messages */}
      <main className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.length === 0 && (
          <div className="text-center text-gray-500 mt-20">
            <p className="text-lg mb-2">Upload a UI screenshot to analyze</p>
            <p className="text-sm">Drag & drop or click the button below</p>
          </div>
        )}

        {messages.map(message => (
          <MessageBubble key={message.id} message={message} />
        ))}

        {isLoading && (
          <div className="flex justify-start">
            <div className="bg-gray-800 rounded-lg px-4 py-3">
              <div className="flex items-center space-x-2">
                <div className="w-2 h-2 bg-blue-500 rounded-full animate-bounce" />
                <div className="w-2 h-2 bg-blue-500 rounded-full animate-bounce [animation-delay:0.1s]" />
                <div className="w-2 h-2 bg-blue-500 rounded-full animate-bounce [animation-delay:0.2s]" />
                <span className="ml-2 text-gray-400">Analyzing screenshot...</span>
              </div>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </main>

      {/* Input Area */}
      <footer className="bg-gray-800 border-t border-gray-700 p-4">
        <div
          className={`border-2 border-dashed rounded-lg p-6 text-center transition-colors ${
            dragActive ? 'border-blue-500 bg-blue-500/10' : 'border-gray-600 hover:border-gray-500'
          }`}
          onDrop={handleDrop}
          onDragEnter={handleDrag}
          onDragOver={handleDrag}
          onDragLeave={handleDrag}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
          />
          <button
            onClick={() => fileInputRef.current?.click()}
            disabled={isLoading}
            className="bg-blue-600 hover:bg-blue-700 disabled:bg-gray-600 disabled:cursor-not-allowed px-6 py-2 rounded-lg font-medium transition-colors"
          >
            {isLoading ? 'Analyzing...' : 'Upload Screenshot'}
          </button>
          <p className="text-gray-500 text-sm mt-2">or drag and drop an image here</p>
        </div>
      </footer>
    </div>
  )
}

// Message Bubble Component
function MessageBubble({ message }: { message: Message }) {
  const isUser = message.type === 'user'

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
      <div className={`max-w-3xl ${isUser ? 'bg-blue-600' : 'bg-gray-800'} rounded-lg overflow-hidden`}>
        {/* User image */}
        {message.imageData && (
          <img
            src={message.imageData}
            alt="Uploaded screenshot"
            className="max-h-64 object-contain"
          />
        )}

        {/* Error message */}
        {message.content && (
          <div className="px-4 py-3 text-red-400">{message.content}</div>
        )}

        {/* Detection result */}
        {message.result && <ResultDisplay result={message.result} />}
      </div>
    </div>
  )
}

// Result Display Component
function ResultDisplay({ result }: { result: DetectionResult }) {
  const [viewMode, setViewMode] = useState<'table' | 'json'>('table')
  const [copied, setCopied] = useState(false)

  const copyJson = async () => {
    // Create a copy without the annotated_image for cleaner JSON
    const jsonToCopy = {
      elements: result.elements,
      summary: result.summary
    }
    await navigator.clipboard.writeText(JSON.stringify(jsonToCopy, null, 2))
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  return (
    <div className="p-4">
      {/* Annotated Image with Bounding Boxes */}
      {result.annotated_image && (
        <div className="mb-4">
          <img
            src={result.annotated_image}
            alt="Annotated screenshot with bounding boxes"
            className="w-full rounded-lg border border-gray-700"
          />
        </div>
      )}

      {/* Summary */}
      <p className="text-gray-300 mb-4">{result.summary}</p>

      {/* Controls */}
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center space-x-2">
          <span className="text-sm text-gray-400">View:</span>
          <button
            onClick={() => setViewMode('table')}
            className={`px-3 py-1 text-sm rounded ${
              viewMode === 'table' ? 'bg-blue-600' : 'bg-gray-700 hover:bg-gray-600'
            }`}
          >
            Table
          </button>
          <button
            onClick={() => setViewMode('json')}
            className={`px-3 py-1 text-sm rounded ${
              viewMode === 'json' ? 'bg-blue-600' : 'bg-gray-700 hover:bg-gray-600'
            }`}
          >
            JSON
          </button>
        </div>

        <button
          onClick={copyJson}
          className="flex items-center space-x-1 text-sm text-gray-400 hover:text-white transition-colors"
        >
          {copied ? (
            <>
              <CheckIcon />
              <span>Copied!</span>
            </>
          ) : (
            <>
              <CopyIcon />
              <span>Copy JSON</span>
            </>
          )}
        </button>
      </div>

      {/* Table View */}
      {viewMode === 'table' && (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-gray-400 border-b border-gray-700">
                <th className="pb-2 pr-4">Type</th>
                <th className="pb-2 pr-4">Description</th>
                <th className="pb-2 pr-4">Region</th>
                <th className="pb-2 pr-4">Confidence</th>
                <th className="pb-2">Bounds</th>
              </tr>
            </thead>
            <tbody>
              {result.elements.map((el, i) => (
                <tr key={i} className="border-b border-gray-700/50">
                  <td className="py-2 pr-4">
                    <span className="bg-blue-600/20 text-blue-400 px-2 py-0.5 rounded text-xs font-medium">
                      {el.type}
                    </span>
                  </td>
                  <td className="py-2 pr-4 text-gray-300">{el.description}</td>
                  <td className="py-2 pr-4 text-gray-400">{el.region}</td>
                  <td className="py-2 pr-4">
                    <span className={`${
                      el.confidence >= 0.8 ? 'text-green-400' :
                      el.confidence >= 0.5 ? 'text-yellow-400' : 'text-red-400'
                    }`}>
                      {(el.confidence * 100).toFixed(0)}%
                    </span>
                  </td>
                  <td className="py-2 text-gray-500 text-xs font-mono">
                    {el.bounds
                      ? `(${el.bounds.x.toFixed(2)}, ${el.bounds.y.toFixed(2)}) ${el.bounds.width.toFixed(2)}x${el.bounds.height.toFixed(2)}`
                      : '-'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* JSON View */}
      {viewMode === 'json' && (
        <pre className="bg-gray-900 rounded p-3 overflow-x-auto text-xs text-gray-300 font-mono">
          {JSON.stringify(result, null, 2)}
        </pre>
      )}

      {/* Element count */}
      <p className="text-xs text-gray-500 mt-3">
        {result.elements.length} element{result.elements.length !== 1 ? 's' : ''} detected
      </p>
    </div>
  )
}

// Icons
function CopyIcon() {
  return (
    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z" />
    </svg>
  )
}

function CheckIcon() {
  return (
    <svg className="w-4 h-4 text-green-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
    </svg>
  )
}

export default App
