# 🧠 GenAI Multi-Tool — Swiss Army Knife for AI Tasks

> **A unified, production-ready GenAI application built with LangChain, Google Gemini, FAISS, and Streamlit — integrating 6 AI-powered modules in a single Python file with full LangSmith observability.**

---

## 🧭 Project Overview

This project demonstrates end-to-end GenAI engineering — from prompt design and LLM integration to RAG pipelines, vector databases, and production monitoring. All 6 modules run from a single `app.py` file via a Streamlit interface, making it easy to demo, deploy, and extend.

Built as part of a deliberate transition from ERP Functional Consulting into Data Science and AI Engineering — this project showcases practical LLM application development skills that are directly relevant to modern AI Engineer roles.

---

## 🗂️ Table of Contents

- [Modules Overview](#-modules-overview)
- [Tech Stack](#-tech-stack)
- [Architecture](#-architecture)
- [Module 1 — Web Researcher](#-module-1--web-researcher)
- [Module 2 — Summarizer](#-module-2--summarizer)
- [Module 3 — Document Chat RAG](#-module-3--document-chat-rag)
- [Module 4 — AI Chatbot](#-module-4--ai-chatbot)
- [Module 5 — CSV Analyst](#-module-5--csv-analyst)
- [Module 6 — Text Translator](#-module-6--text-translator)
- [Module 7 — Code Explainer](#-module-7--code-explainer-python--sql)
- [Module 8 — Image Description](#-module-8--image-description-gemini-vision)
- [LangSmith Observability](#-langsmith-observability)
- [How to Run](#-how-to-run)
- [Project Structure](#-project-structure)
- [Key Learnings](#-key-learnings)
- [Future Scope](#-future-scope)

---

## 📦 Modules Overview

| Module | What it does | Core Tech |
|---|---|---|
| 🔍 Web Researcher | Searches the web and summarizes findings using LLM | DuckDuckGo + LangChain + Gemini |
| ✍️ Summarizer | Summarizes pasted text or uploaded documents | PyMuPDF + python-docx + Gemini |
| 📄 Document Chat (RAG) | Ask questions about uploaded PDF/DOCX files | FAISS + Embeddings + LangChain RAG |
| 🧠 AI Chatbot | General assistant with memory and 5 personas | LangChain Memory + Gemini |
| 📊 CSV Analyst | Ask plain English questions about any CSV dataset | Pandas + LangChain + Gemini |
| 🔄 Text Translator | Translate text across 20+ languages with tone control | Gemini + Prompt Engineering |
| 💻 Code Explainer | Explain, debug, optimise Python/SQL code across 5 modes | Gemini + Prompt Engineering |
| 🖼️ Image Description | Analyse images using Gemini Vision across 6 modes | Gemini Vision + Multimodal LangChain |

---

## 🛠️ Tech Stack

| Layer | Tool | Purpose |
|---|---|---|
| LLM | Google Gemini 2.0 Flash | Core language model for all modules |
| Framework | LangChain | LLM orchestration, memory, chains |
| Vector Database | FAISS (local) | Document chunk storage and retrieval |
| Embeddings | Google Generative AI Embeddings | Text → vector conversion for RAG |
| Web Search | DuckDuckGo Search | Free, no-API-key web search |
| Document Parsing | PyMuPDF (PDF) + python-docx (DOCX) | Extract text from uploaded files |
| Observability | LangSmith | Full LLM call tracing and monitoring |
| Vision | Gemini Vision (multimodal) | Image understanding and description |
| Code Analysis | Gemini + Prompt Engineering | Python/SQL explanation, debugging, optimisation |
| Syntax Highlighting | Streamlit `st.code()` | Code display with language-specific highlighting |
| Base64 Encoding | Python `base64` | Image bytes → base64 for Gemini Vision API |
| Streaming | LangChain `llm.stream()` + `st.write_stream()` | Real-time token-by-token response rendering |
| UI | Streamlit | Single-file web application |
| Environment | python-dotenv | Secure API key management |

---

## 🏗️ Architecture

```
User (Browser)
     │
     ▼
Streamlit UI (app.py)
     │
     ├── Sidebar Navigation → Module Router
     │
     ├── Module 1: Web Researcher
     │     ├── DuckDuckGo Search API (free, no key needed)
     │     ├── Gemini LLM — invoke() → summarize results
     │     └── clean() → st.write_stream() → real-time output
     │
     ├── Module 2: Summarizer
     │     ├── PyMuPDF / python-docx (extract text)
     │     ├── RecursiveCharacterTextSplitter (chunk long docs)
     │     ├── Map-Reduce (chunk summaries → final summary)
     │     └── stream_response() → st.write_stream()
     │
     ├── Module 3: Document Chat (RAG)
     │     ├── PyMuPDF / python-docx (extract text)
     │     ├── RecursiveCharacterTextSplitter (chunk)
     │     ├── Google Embeddings (text → vectors)
     │     ├── FAISS VectorStore (store + similarity search)
     │     ├── Top-4 chunk retrieval → context injection
     │     └── stream_response() → st.write_stream()
     │
     ├── Module 4: AI Chatbot
     │     ├── Session State (last 10 turns memory)
     │     ├── 5 System Prompt Personas
     │     └── stream_response() → st.write_stream()
     │
     ├── Module 5: CSV Analyst
     │     ├── Pandas (load, profile, describe)
     │     ├── Data context injection into prompt
     │     └── stream_response() → st.write_stream()
     │
     ├── Module 6: Translator
     │     ├── 20+ language prompt engineering
     │     └── stream_response() → st.write_stream()
     │
     ├── Module 7: Code Explainer
     │     ├── 5 Mode-specific prompt templates
     │     ├── Dynamic system prompt (language + level)
     │     ├── Session history (st.session_state)
     │     └── stream_response() → st.write_stream()
     │
     └── Module 8: Image Description
           ├── PyMuPDF / base64 encoding (uploaded file)
           ├── URL passthrough (image URL)
           ├── Multimodal HumanMessage [image + text]
           ├── Gemini Vision (image + text → response)
           ├── 6 Mode-specific vision prompts
           └── stream_vision() → st.write_stream()
                    │
                    ▼
          ┌─────────────────────┐
          │   LangSmith Tracing │
          │  All modules logged │
          │  Tokens · Cost · ms │
          └─────────────────────┘
                    │
                    ▼
          ┌─────────────────────┐
          │  clean() + Streaming│
          │  chunk → yield →    │
          │  st.write_stream()  │
          └─────────────────────┘

```

---

## 🔍 Module 1 — Web Researcher

### What it does
Takes a user query, searches the web using DuckDuckGo, collects top N results, and uses Gemini to synthesize a comprehensive research summary with source citations.

### Components

**DuckDuckGo Search (`duckduckgo-search`)**
- Free web search — no API key required
- Returns title, URL, and body snippet for each result
- User controls number of sources (3–8) via a slider
- Privacy-friendly — doesn't track searches

**LangChain Message Schema**
- `SystemMessage` — sets the assistant's role as a research expert
- `HumanMessage` — passes the query + all search results as context
- Gemini reads all sources together and synthesizes a single coherent answer

**Prompt Design**
- Instructs the model to use `[Source N]` notation — grounds answers in actual search results
- Asks for bullet-point structure for scannability
- Prevents hallucination by constraining the model to only use provided context

**Output**
- Structured research summary with cited sources
- Clickable source links rendered as pills below the summary

### Interview Talking Point
> *"Instead of a simple chatbot, I built a research agent that grounds every answer in live web data — reducing hallucination by constraining the LLM to only synthesize from retrieved sources. This is the same principle behind RAG, applied to web search."*

---

## ✍️ Module 2 — Summarizer

### What it does
Accepts text input or uploaded PDF/DOCX files and generates structured summaries in multiple styles and languages. Handles long documents using a map-reduce summarization strategy.

### Components

**Document Parsing**
- **PyMuPDF (`fitz`)** — extracts text from PDFs page by page, handles multi-page documents
- **python-docx** — extracts paragraph-level text from Word documents
- Both parsers strip empty paragraphs and normalize whitespace

**RecursiveCharacterTextSplitter (LangChain)**
- Splits long documents into overlapping chunks (`chunk_size=8000`, `chunk_overlap=500`)
- Recursive splitting respects natural boundaries — paragraphs → sentences → words
- Overlap ensures context isn't lost at chunk boundaries

**Map-Reduce Summarization**
- For documents with multiple chunks — summarizes each chunk independently (map step)
- Combines all chunk summaries into one final cohesive summary (reduce step)
- This handles documents of any length without hitting LLM token limits

**Prompt Engineering**
- 4 summary styles: Bullet Points, Paragraph, Executive Summary, ELI5
- 3 length options: Short, Medium, Detailed
- 5 output languages: English, Hindi, French, Spanish, German
- All style/length/language preferences injected dynamically into the prompt

**Word Count Stats**
- Shows original word count, summary word count, and % reduction
- Gives users a quantitative sense of compression achieved

### Interview Talking Point
> *"For long documents, a naive approach of passing the entire text to the LLM fails due to token limits. I implemented a map-reduce strategy — summarize each chunk, then summarize the summaries — which scales to documents of any length."*

---

## 📄 Module 3 — Document Chat (RAG)

### What it does
Implements a full Retrieval-Augmented Generation (RAG) pipeline — uploads a document, indexes it in a FAISS vector store, and answers user questions by retrieving the most relevant chunks and passing them to Gemini as context.

### Components

**Document Parsing**
- Same PyMuPDF + python-docx pipeline as the Summarizer module
- Text extracted page by page / paragraph by paragraph

**RecursiveCharacterTextSplitter**
- Smaller chunks here (`chunk_size=1000`, `chunk_overlap=150`) compared to Summarizer
- Smaller chunks = more precise retrieval — each chunk covers a specific topic
- Overlap ensures questions spanning two sections are still answered correctly

**Google Generative AI Embeddings**
- Converts each text chunk into a high-dimensional vector
- Uses `models/embedding-001` — Google's embedding model
- Semantic similarity: chunks about similar topics end up close together in vector space

**FAISS Vector Store**
- Facebook AI Similarity Search — local, no server required
- Stores all chunk vectors in memory
- On each question: converts question to vector → finds top-4 most similar chunks via cosine similarity
- Retrieval is fast (~milliseconds) even for large documents

**RAG Chain**
- Retrieved chunks become the `context` in the prompt
- System message instructs Gemini to answer ONLY from provided context
- This grounds the model — prevents hallucination and keeps answers document-specific
- If answer isn't in document, model is instructed to say so clearly

**Conversation Memory**
- Full chat history stored in `st.session_state`
- Users can ask follow-up questions — context builds naturally
- Clear Chat button resets history without re-indexing the document

**Caching**
- Document is indexed only once per upload — `st.session_state` persists the vector store
- Re-uploading the same file skips re-indexing (checked by filename)

### Interview Talking Point
> *"RAG solves the fundamental limitation of LLMs — they can't access private or recent documents. By embedding document chunks into FAISS and retrieving semantically similar sections at query time, I give Gemini access to any document without fine-tuning. The chunk size and overlap are critical tuning parameters — too large and retrieval is imprecise, too small and you lose context."*

---

## 🧠 Module 4 — AI Chatbot

### What it does
A general-purpose conversational AI with 5 specialized personas, full multi-turn conversation memory, and automatic context management to stay within token limits.

### Components

**5 Personas via System Prompts**
- General Assistant — balanced, helpful responses
- Data Science Mentor — code-focused, practical DS/ML guidance
- JDE ERP Expert — JD Edwards domain knowledge
- Python Code Helper — clean code with best practices
- Business Analyst — requirements, user stories, technical specs

Each persona is a carefully crafted system prompt that shapes the model's tone, vocabulary, and focus area. Switching personas automatically clears chat history to avoid context confusion.

**Multi-Turn Conversation Memory**
- Full chat history stored in `st.session_state` as a list of `{role, content}` dicts
- On each new message: last 10 turns of history are injected as `HumanMessage` / `AIMessage` objects
- LangChain's message schema (`HumanMessage`, `SystemMessage`, `AIMessage`) structures the conversation correctly for the LLM
- 10-turn window prevents token overflow on long conversations while maintaining coherent context

**Why 10 turns?**
- Gemini 2.0 Flash has a 1M token context window — more than enough
- But API costs scale with tokens — capping at 10 turns balances coherence vs efficiency
- For most conversations, 10 turns of history is sufficient for natural follow-ups

### Interview Talking Point
> *"Conversation memory in LLMs is stateless by default — each API call is independent. I simulate memory by maintaining a message history in session state and injecting the last N turns into every API call. This is the same principle used in production chatbots — the key design decision is how many turns to retain, balancing coherence against token cost."*

---

## 📊 Module 5 — CSV Analyst

### What it does
Accepts any CSV file and answers plain English questions about the data by passing dataset metadata and statistics to Gemini as context — no code execution required.

### Components

**Pandas Data Profiling**
- Automatically extracts: shape, column names, dtypes, first 5 rows, descriptive statistics, null counts
- This profile becomes the "context" passed to the LLM
- Gives Gemini enough information to answer most analytical questions accurately

**Context-Augmented Prompting**
- Instead of running Python code against the dataframe, the dataset profile is injected into the prompt
- Gemini reasons over the statistics and metadata to answer questions
- Works for questions like "which column has most variation", "what are key insights", "are there outliers"

**Quick Question Buttons**
- 4 pre-built questions as clickable buttons — lowers the barrier for non-technical users
- Questions stored in `st.session_state` — clicking a button auto-fills the text input
- Covers the most common analytical questions out of the box

**Data Preview + Info Expanders**
- Interactive table preview (first 10 rows)
- Column types and null value counts in expandable sections
- Gives users full visibility into their data before querying

### Limitation & Honest Framing
For complex aggregations (e.g. "total revenue by region") exact answers require running actual Pandas code. This module uses LLM reasoning over statistics — best for insight questions, not precise calculations. A future enhancement would add a LangChain Pandas Agent for code execution.

### Interview Talking Point
> *"I deliberately chose context-augmented prompting over a code-execution agent for this module — it's simpler, safer, and sufficient for most analytical questions. The tradeoff is precision on complex aggregations. I documented this as a known limitation and future scope item — showing I understand where each approach breaks down."*

---

## 🔄 Module 6 — Text Translator

### What it does
Translates text between 20+ languages with tone control, formatting preservation, and optional translation notes explaining cultural nuances.

### Components

**20+ Language Support**
- Covers major global languages including Lao — directly relevant to the F42119 forecasting project's client geography
- Language list covers Europe, Asia, Middle East, and Southeast Asia
- Auto Detect option lets Gemini identify the source language automatically

**Prompt Engineering for Translation**
- Tone control (Formal, Casual, Professional) injected into prompt — same text translated differently based on context
- Formatting preservation instruction — bullet points, paragraphs, and structure maintained in translation
- Optional Translation Notes — asks model to explain cultural nuances or translation choices
- "No preamble" instruction prevents the model from adding unnecessary explanatory text before the translation

**Swap Languages**
- One-click swap of source and target languages
- Useful for back-translation — translate, then swap to verify accuracy
- Implemented via `st.session_state` update + `st.rerun()`

**Side-by-Side Display**
- Original and translation shown in two columns for easy comparison
- `st.code()` block below for easy copying of translated text

**Why LLM over Google Translate API?**
- LLM translation understands context — "bank" translates differently in financial vs river contexts
- Tone control is impossible with traditional translation APIs
- Cultural nuance notes add educational value
- No additional API key required — uses existing Gemini key

### Interview Talking Point
> *"Traditional translation APIs like Google Translate are word-for-word — they miss context and tone. By using an LLM, I get context-aware translation that handles ambiguous words correctly, respects formal vs casual register, and can explain cultural nuances. The tradeoff is higher latency and cost per call — acceptable for a portfolio app, but worth noting for high-volume production use."*

---


## 💻 Module 7 — Code Explainer (Python / SQL)

### What it does
Accepts Python or SQL code and analyses it across 5 modes — line-by-line explanation, high-level summary, bug detection, optimisation, and Python ↔ SQL conversion. Explanation depth adjusts based on the selected level (Beginner / Intermediate / Expert).

### Components

**5 Analysis Modes**
Each mode has a carefully engineered prompt tailored to its purpose:

- **Explain Line by Line** — breaks down every line or logical block, explains what it does and why it's written that way. Includes best practices and an improved version if requested.
- **High-Level Summary** — covers the overall purpose, key components, and Input → Process → Output flow. Best for understanding unfamiliar codebases quickly.
- **Find Bugs & Issues** — checks for syntax errors, logical bugs, performance problems (N+1 queries for SQL, inefficient loops for Python), security vulnerabilities (SQL injection, hardcoded credentials), unhandled edge cases (nulls, empty datasets, division by zero), and code smell.
- **Optimise & Improve** — rewrites the code with performance improvements and explains each change. Provides a before vs after comparison so the improvement is clearly visible.
- **Convert Python ↔ SQL** — converts Pandas code to SQL equivalent or SQL to Pandas. Includes a side-by-side comparison of corresponding operations and notes on behavioural differences and performance considerations.

**Dynamic Prompt Engineering**
- Language (Python / SQL / Auto Detect) injected into system prompt — shapes the model's vocabulary and focus
- Explanation level (Beginner / Intermediate / Expert) controls depth and technical vocabulary
- Mode-specific prompt templates ensure each analysis type gets the most relevant output
- Optional flags: "Include best practices" and "Show improved version" toggle additional prompt instructions on/off

**Two-Tab Output Layout**
- **Explanation tab** — streams the analysis in real time using `st.write_stream()`
- **Your Code tab** — displays original code with syntax highlighting (`language='python'` or `language='sql'`)
- Side-by-side tabs let users reference the original code while reading the explanation

**Explanation History**
- Every analysis saved to `st.session_state['ce_history']` as a list of dicts
- History shown in a collapsible expander with code and explanation preserved
- Clear History button resets session without reloading the app
- Useful for comparing multiple analyses of different code snippets in one session

**Streaming**
- Full streaming via `stream_response()` helper — tokens appear in real time
- Particularly impactful for long line-by-line explanations where the user would otherwise wait 10+ seconds for the full response

### Interview Talking Point
> *"Code explanation is a perfect use case for LLMs because it requires synthesizing multiple layers of understanding — syntax, semantics, intent, and best practices — simultaneously. I built 5 distinct modes with tailored prompts rather than a single generic prompt, because 'explain this code' and 'find bugs in this code' require completely different reasoning approaches from the model. The Python ↔ SQL conversion mode is particularly relevant to my background — it directly bridges the gap between ERP SQL queries I wrote in JDE and the Pandas pipelines I build in data science projects."*

---

## 🖼️ Module 8 — Image Description (Gemini Vision)

### What it does
Accepts uploaded images (JPG, PNG, WEBP, GIF) or image URLs and uses Gemini's multimodal vision capability to analyse and describe the image across 6 modes. Supports multilingual output and allows downloading the analysis as a text file.

### Components

**Gemini Vision — Multimodal Input**
Unlike the other 7 modules which send text-only messages to Gemini, this module sends a **multimodal message** containing both an image and a text prompt simultaneously. Gemini 2.0 Flash natively understands image content — no separate vision API or model is needed.

The image is passed to Gemini in two ways:
- **Uploaded file** → read as bytes → encoded as base64 → passed as a `data:image/jpeg;base64,...` URL in the message content
- **Image URL** → passed directly as a URL — Gemini fetches and reads it internally

**LangChain Multimodal Message Structure**
```python
HumanMessage(content=[
    {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{img_base64}"}
    },
    {
        "type": "text",
        "text": prompt_text
    }
])
```
This follows the OpenAI-compatible multimodal message format that LangChain uses — a list of content blocks where each block is either text or an image. Gemini processes both blocks together in a single inference call.

**6 Analysis Modes**

- **General Description** — overall summary of the image: main subject, setting, colors, mood, and notable elements. Best for quick understanding of any image.
- **Detailed Analysis** — comprehensive breakdown covering subject, background, colors, lighting, composition, visible text, and unusual details. Best for photographs and complex scenes.
- **Extract Text (OCR)** — extracts all visible text from the image exactly as it appears, preserving formatting (tables, lists, paragraphs). Best for screenshots, scanned documents, signboards, and whiteboard photos.
- **Identify Objects** — lists every object visible in the image with its location (top-left, center, background), quantity, and notable characteristics. Best for product images, inventory photos, and scene understanding.
- **Analyse Chart / Graph** — specifically designed for data visualizations. Identifies chart type, reads axis labels and values, describes trends and patterns, flags anomalies, and states the overall conclusion. Directly relevant for analysing EDA plots and dashboard screenshots.
- **Custom Question** — user types any free-form question about the image. Gemini answers based on what it sees. Best for specific queries like "what brand is this?", "how many people are in this image?", or "what is the error message shown?"

**MIME Type Handling**
Different image formats require different MIME types when encoding as base64. The module maps extensions to correct MIME types:
Correct MIME type ensures Gemini decodes the image correctly — an incorrect MIME type causes silent failures or garbled analysis.

**Detail Level Control**
Three levels — Brief, Standard, Comprehensive — injected into every prompt. This gives users control over response length and depth without changing the mode. A Brief chart analysis gives the headline insight; a Comprehensive analysis covers every data point visible.

**Multilingual Output**
6 languages supported including Lao — directly relevant to the F42119 forecasting project's client geography. Output language is injected at the end of every mode prompt, ensuring the entire response (not just a translation) is generated in the target language.

**Dedicated Vision Streaming Generator**
The image module uses its own `stream_vision()` generator function rather than the shared `stream_response()` helper — because vision requires a different LLM call pattern (multimodal message vs text-only messages). Both generators use `llm.stream()` internally but with different message structures.

```python
def stream_vision(msg):
    for chunk in vision_llm.stream([msg]):
        if chunk.content:
            yield chunk.content
```

**Download Analysis**
`st.download_button()` exports the full analysis as a `.txt` file named after the mode — e.g. `image_analysis_analyse_chart_graph.txt`. Useful for saving OCR output or chart analysis for reporting.

**Analysis History**
- Saved to `st.session_state['img_history']` with filename, mode, language, and response
- Shown in collapsible expanders — useful for comparing analyses of multiple images
- Clear History button resets without reloading

### Interview Talking Point
> *"Image description was the most technically interesting module to build because it required understanding multimodal LLM architecture — how to structure a message that contains both image bytes and a text prompt in a single API call. The key insight is that Gemini treats the image and text as a combined input, not sequential — it reasons over both simultaneously. The Chart / Graph mode is particularly relevant to data science work — being able to programmatically describe a visualization opens up possibilities like automated report generation and dashboard summarization, which are real enterprise use cases."*

---


## 🔭 LangSmith Observability

### What it does
LangSmith traces every LLM call across all 6 modules — logging inputs, outputs, token counts, latency, and costs in real time. Accessible at [smith.langchain.com](https://smith.langchain.com).

### How it works
LangChain automatically intercepts every LLM call when these environment variables are set:

```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your_key
LANGCHAIN_PROJECT=genai-multi-tool
```

No code changes needed in individual modules — tracing is transparent and automatic.

### What you can see in LangSmith

| Metric | What it tells you |
|---|---|
| Input / Output | Full prompt sent to LLM + response received |
| Token count | How many tokens each call consumed |
| Latency | How long each LLM call took |
| Cost | Estimated cost per call in USD |
| Status | Green (success) / Red (error) |
| Model | Which Gemini model was used |

### Why this matters for interviews
LangSmith demonstrates production mindset — you're not just building a demo, you're monitoring it. This is what separates a junior "notebook developer" from an AI Engineer who thinks about observability, debugging, and cost management in production systems.

### Interview Talking Point
> *"I integrated LangSmith from day one — not as an afterthought. In production, you need to know which prompts are slow, which are expensive, and which are failing. LangSmith gives me full visibility into every LLM call across all 6 modules without changing any module code — it's a cross-cutting concern handled at the infrastructure level."*

---


## ⚡ Streaming Responses

### What it does
Instead of waiting for the complete LLM response before displaying anything, streaming renders tokens in real time as Gemini generates them — making the app feel significantly faster and more responsive.

### How it works

**Without streaming (old approach):**
```python
response = llm.invoke(messages)       # wait for full response
st.markdown(clean(response.content))  # display all at once
```

**With streaming (new approach):**
```python
st.write_stream(stream_response(messages))  # tokens appear as generated
```

The difference is noticeable — a 500-word response that takes 8 seconds to generate appears word by word from the first second, rather than showing nothing for 8 seconds then appearing all at once.

### Core Components

**`clean()` function**
Normalises LLM output before rendering — handles two edge cases:
- **List content blocks** — Gemini Vision returns multimodal responses as a list of content blocks (image block + text block). `clean()` joins only the text blocks into a single string.
- **Escaped characters** — some responses contain literal `\n` and `\t` strings instead of actual newlines and tabs. `clean()` replaces these so formatting renders correctly in Streamlit.

```python
def clean(text):
    if isinstance(text, list):
        text = " ".join([
            block.get("text", "") if isinstance(block, dict)
            else str(block) for block in text
        ])
    return text.replace('\\n', '\n').replace('\\t', '\t')
```

**`stream_response()` generator**
Used by all text-based modules (Modules 1–7). Calls `llm.stream()` which returns an iterator of chunks — each chunk contains a partial response. Applies `clean()` to each chunk before yielding:

```python
def stream_response(messages):
    llm = get_llm(streaming=True)
    for chunk in llm.stream(messages):
        content = chunk.content
        if content:
            if isinstance(content, list):
                content = " ".join([
                    block.get("text", "") if isinstance(block, dict)
                    else str(block) for block in content
                ])
            content = content.replace('\\n', '\n').replace('\\t', '\t')
            yield content
```

**`stream_vision()` generator**
Used exclusively by Module 8 (Image Description). Identical cleaning logic but operates on a separate vision LLM instance that accepts multimodal messages:

```python
def stream_vision(msg):
    for chunk in vision_llm.stream([msg]):
        content = chunk.content
        if content:
            if isinstance(content, list):
                content = " ".join([
                    block.get("text", "") if isinstance(block, dict)
                    else str(block) for block in content
                ])
            content = content.replace('\\n', '\n').replace('\\t', '\t')
            yield content
```

**`st.write_stream()`**
Streamlit's built-in streaming renderer. Accepts any Python generator and renders each yielded string token in real time. Returns the full concatenated response text after streaming completes — used where the response text is needed after display:

```python
# Capture when needed after streaming
response_text = st.write_stream(stream_response(messages))

# Discard when display only
st.write_stream(stream_response(messages))
```

### When to capture `response_text`

| Module | Captured? | Used for |
|---|---|---|
| Web Researcher | ❌ No | Display only |
| Summarizer | ✅ Yes | Word count calculation |
| RAG Chat | ✅ Yes | Saving to chat history |
| AI Chatbot | ✅ Yes | Saving to chat history |
| Translator | ✅ Yes | `st.code()` copy block |
| Code Explainer | ✅ Yes | Session history saving |
| Image Description | ✅ Yes | Download button |
| Web Researcher | ❌ No | Display only |
| CSV Analyst | ❌ No | Display only |

### Why two separate generators?
`stream_response()` and `stream_vision()` are intentionally kept separate despite identical cleaning logic because:
- They use different LLM instances (`get_llm()` vs `vision_llm`)
- They accept different message types (list of messages vs single multimodal message)
- Keeping them separate makes future changes to either path easier without affecting the other

### Interview Talking Point
> *"Streaming is a UX decision as much as a technical one. The perceived performance of an LLM app is dramatically better with streaming — users start reading the response immediately rather than staring at a spinner. The technical challenge was normalising Gemini's response format — it can return either a plain string or a list of content blocks depending on whether the input was text-only or multimodal. The `clean()` function handles both cases transparently so the streaming generators don't need to know which format they'll receive."*

---

## ▶️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/yourgithub/genai-multi-tool.git
cd genai-multi-tool
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Create `.env` file
```
GOOGLE_API_KEY=your_gemini_api_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=genai-multi-tool
```

### 5. Run the app
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 📋 Requirements

```
streamlit
langchain
langchain-google-genai
langchain-community
langchain-core
langsmith
faiss-cpu
pymupdf
python-docx
duckduckgo-search
python-dotenv
tiktoken
sentence-transformers
pandas
```

---

## 📂 Project Structure

```
genai-multi-tool/
├── app.py              # Single file — all 6 modules
├── .env                # API keys (never commit this)
├── .gitignore          # Hides .env, venv, __pycache__
├── requirements.txt    # All dependencies
└── README.md           # This file
```

---

## 🧠 Key Learnings

**1. RAG chunk size is a critical hyperparameter**
Chunk size of 1000 with overlap of 150 gave precise retrieval. Larger chunks (5000+) returned too much irrelevant context — Gemini got confused. Smaller chunks (200) lost sentence-level context. 1000 is a good default starting point for most documents.

**2. System prompts are the most powerful tuning lever**
The same Gemini model behaves completely differently with different system prompts. The JDE ERP Expert persona and Data Science Mentor persona produce dramatically different responses to the same question — no fine-tuning required.

**3. LangSmith catches errors you'd never find otherwise**
The 429 quota error showed up as a red trace in LangSmith with full error detail before it even appeared in the Streamlit UI. Observability first is the right mindset.

**4. Map-reduce is essential for long document summarization**
A single document can exceed LLM token limits. Summarizing chunks independently then combining summaries scales to any document length — this is the same principle used in production document processing pipelines.

**5. DuckDuckGo search is surprisingly capable for a free tool**
No API key, no rate limits for normal usage, returns clean title + body + URL. Sufficient for a portfolio app and avoids the cost and complexity of Bing or Google Search APIs.

**6. Session state management is the hardest part of Streamlit apps**
Streamlit reruns the entire script on every interaction. Managing chat history, uploaded documents, and vector stores across reruns via `st.session_state` requires careful design — especially when switching between modules.

**7. Streaming requires a different LLM call pattern**
`llm.invoke()` returns a complete response object. `llm.stream()` returns a generator of chunks. You can't mix them — switching to streaming required updating every module's response handling. The `clean()` function was critical because streamed chunks from Gemini Vision sometimes arrive as list content blocks rather than plain strings — without cleaning, the UI renders raw Python list syntax instead of readable text.

**8. Multimodal messages have a strict structure**
Gemini Vision requires a specific message format — a list of content blocks where each block is either `{"type": "image_url", "image_url": {...}}` or `{"type": "text", "text": "..."}`. Getting this wrong silently fails or produces garbled output. Base64 encoding the image bytes and prefixing with the correct MIME type (`data:image/jpeg;base64,...`) is mandatory for uploaded files — URL-based images are simpler but require the image to be publicly accessible.

**9. Prompt mode specialisation beats generic prompts**
Both the Code Explainer and Image Description modules have 5–6 distinct modes, each with a carefully tailored prompt. A single generic prompt ("explain this code" or "describe this image") produces mediocre results across all use cases. Specialised prompts for bug detection, chart analysis, OCR, and code conversion each produce dramatically better outputs than one-size-fits-all prompting.

**10. Two streaming generators are better than one**
It's tempting to merge `stream_response()` and `stream_vision()` into one function since the cleaning logic is identical. Keeping them separate proved the right call — vision requires a different LLM instance, a different message structure, and may need different error handling in the future. Premature consolidation would have made both harder to maintain.

---

## 🔭 Future Scope

- [ ] Add LangChain Pandas Agent to CSV Analyst for precise code-execution based answers
- [X] Add image description module using Gemini Vision
- [X] Add code explainer module for Python/SQL
- [X] Implement streaming responses for faster perceived latency
- [ ] Add LangSmith evaluation datasets for automated prompt quality testing
- [ ] Deploy to Streamlit Cloud or Hugging Face Spaces
- [ ] Add user authentication for multi-user deployment

---

## 👤 Author

**BikashBIOS**


[![GitHub](https://img.shields.io/badge/GitHub-BikashBIOS-black)](https://github.com/BikashBIOS)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-bikash-ranjan-ojha-5b4953178-blue)](https://linkedin.com/in/bikash-ranjan-ojha-5b4953178)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-bikash--ranjan--ojha--5b4953178-blue)](https://linkedin.com/in/bikash-ranjan-ojha-5b4953178)


---

## ⭐ If you found this useful, please star the repo!
