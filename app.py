# =============================================================
# GenAI Multi-Tool — Swiss Army Knife
# 6 Modules: Web Researcher, Summarizer, Document Chat (RAG),
#            AI Chatbot, CSV Analyst, Text Translator
# LangChain + Google Gemini + FAISS + Streamlit
# Author: Bikashics | IBM India → Data Science
# =============================================================

import os
import time
import warnings
warnings.filterwarnings('ignore')

import streamlit as st
from dotenv import load_dotenv
load_dotenv()

# ── LangSmith Tracing ─────────────────────────────────────────
from langsmith import Client

def setup_langsmith_tracing():
    os.environ["LANGCHAIN_TRACING_V2"]  = "true"
    os.environ["LANGCHAIN_ENDPOINT"]    = "https://api.smith.langchain.com"
    os.environ["LANGCHAIN_API_KEY"]     = os.getenv("LANGCHAIN_API_KEY")
    os.environ["LANGCHAIN_PROJECT"]     = os.getenv("LANGCHAIN_PROJECT", "genai-multi-tool")

    try:
        client = Client()
        st.sidebar.success("✅ LangSmith Tracing Active")
        return True
    except Exception as e:
        st.sidebar.warning(f"⚠️ LangSmith not connected: {str(e)}")
        return False

setup_langsmith_tracing()

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="GenAI Multi-Tool",
    page_icon="🧠",
    layout="wide"
)

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .block-container { padding-top: 2.5rem; }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.5px;
        margin-top: 2rem;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #8B9EC7;
        margin-top: -0.4rem;
        margin-bottom: 1rem;
    }
    .module-badge {
        background: #1e3a5f;
        color: #60A5FA;
        border-radius: 6px;
        padding: 0.2rem 0.6rem;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .card {
        background: #1a1f2e;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #2a3347;
        margin-bottom: 1rem;
    }
    .card-title {
        font-size: 1rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 0.5rem;
    }
    .result-box {
        background: #0f1117;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        border-left: 3px solid #3B82F6;
        color: #CBD5E1;
        font-size: 0.9rem;
        line-height: 1.7;
        margin-top: 0.8rem;
        white-space: pre-wrap;
    }
    .source-pill {
        display: inline-block;
        background: #1e3a5f;
        color: #93C5FD;
        border-radius: 20px;
        padding: 0.15rem 0.6rem;
        font-size: 0.72rem;
        margin: 0.2rem 0.1rem;
    }
    .chat-user {
        background: #1e3a5f;
        border-radius: 10px 10px 2px 10px;
        padding: 0.7rem 1rem;
        color: #E2E8F0;
        margin: 0.4rem 0;
        max-width: 80%;
        margin-left: auto;
        font-size: 0.9rem;
    }
    .chat-ai {
        background: #1a1f2e;
        border-radius: 10px 10px 10px 2px;
        padding: 0.7rem 1rem;
        color: #CBD5E1;
        margin: 0.4rem 0;
        max-width: 80%;
        font-size: 0.9rem;
        border-left: 3px solid #3B82F6;
    }
    .stButton > button {
        background: linear-gradient(135deg, #2563EB, #1d4ed8);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1d4ed8, #1e40af);
    }
    .stTextInput > div > input,
    .stTextArea > div > textarea {
        background: #1a1f2e !important;
        color: #E2E8F0 !important;
        border: 1px solid #2a3347 !important;
        border-radius: 8px !important;
    }
    div[data-testid="stSelectbox"] > div {
        background: #1a1f2e;
        border: 1px solid #2a3347;
        border-radius: 8px;
    }
    .stAlert { border-radius: 8px; }
    section[data-testid="stSidebar"] {
        background: #0d1117;
        border-right: 1px solid #2a3347;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# LLM SETUP
# ══════════════════════════════════════════════════════════════

@st.cache_resource
def get_llm(streaming=False):
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.3,
        streaming=streaming,
    )

@st.cache_resource
def get_embeddings():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

def stream_response(messages):
    """Stream LLM response token by token with cleaning."""
    llm = get_llm(streaming=True)
    for chunk in llm.stream(messages):
        content = chunk.content
        if content:
            # Handle list content blocks (multimodal responses)
            if isinstance(content, list):
                content = " ".join([
                    block.get("text", "") if isinstance(block, dict) 
                    else str(block) for block in content
                ])
            # Clean escape sequences
            content = content.replace('\\n', '\n').replace('\\t', '\t')
            yield content

def clean(text):
    if isinstance(text, list):
        text = " ".join([block.get("text", "") if isinstance(block, dict) else str(block) for block in text])
    return text.replace('\\n', '\n').replace('\\t', '\t')
# ══════════════════════════════════════════════════════════════
# MODULE 1 — WEB RESEARCHER
# ══════════════════════════════════════════════════════════════

def module_web_researcher():
    st.markdown('<div class="hero-title">🔍 Web Researcher</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Ask anything — searches the web and summarizes findings using Gemini</div>',
                unsafe_allow_html=True)

    query = st.text_input("What do you want to research?",
                          placeholder="e.g. Latest trends in demand forecasting for supply chain 2025")

    num_results = st.slider("Number of sources", 3, 8, 5, key="num_results")
    search_btn = st.button("🔍 Research", key="research_btn")

    if search_btn and query:
        with st.spinner("Searching the web and analyzing results..."):
            try:
                from duckduckgo_search import DDGS
                from langchain_core.messages import HumanMessage, SystemMessage

                llm = get_llm()

                # Web search
                results = []
                for attempt in range(3):  # retry up to 3 times
                    try:
                        with DDGS() as ddgs:
                            results = list(ddgs.text(query, max_results=num_results))
                        if results:
                            break
                        time.sleep(1)  # wait 1 sec before retry
                    except Exception:
                        time.sleep(1)

                if not results:
                    st.warning("No results found. Try a different query.")
                    return

                # Build context from search results
                context = ""
                sources = []
                for i, r in enumerate(results):
                    context += f"\nSource {i+1}: {r.get('title','')}\n{r.get('body','')}\n"
                    sources.append({'title': r.get('title',''), 'href': r.get('href','')})

                # LLM summarization
                messages = [
                    SystemMessage(content="""You are an expert research assistant.
                    Given web search results, provide a comprehensive, well-structured answer.
                    Use bullet points for key findings. Be factual and cite which source
                    supports each point using [Source N] notation."""),
                    HumanMessage(content=f"Research query: {query}\n\nSearch results:\n{context}\n\nProvide a comprehensive research summary.")
                ]

                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">📋 Research Summary</div>', unsafe_allow_html=True)
                st.write_stream(stream_response(messages))
                st.markdown('</div>', unsafe_allow_html=True)

                st.markdown('<br><div class="card-title">🌐 Sources</div>', unsafe_allow_html=True)
                for s in sources:
                    if s['href']:
                        st.markdown(f'<span class="source-pill"><a href="{s["href"]}" target="_blank" style="color:#93C5FD;text-decoration:none;">🔗 {s["title"][:60]}...</a></span>',
                                    unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Error: {str(e)}")


# ══════════════════════════════════════════════════════════════
# MODULE 2 — SUMMARIZER
# ══════════════════════════════════════════════════════════════

def module_summarizer():
    st.markdown('<div class="hero-title">✍️ Summarizer</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Paste any text or upload a document — get a clean, structured summary</div>',
                unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["📝 Paste Text", "📂 Upload Document"])

    with tab1:
        text_input = st.text_area("Paste your text here",
                                  height=250,
                                  placeholder="Paste any article, report, email, or document text here...")

        col1, col2, col3 = st.columns(3)
        with col1:
            summary_style = st.selectbox("Summary Style",
                ["Bullet Points", "Paragraph", "Executive Summary", "ELI5 (Simple)"],
                key="sum_style")
        with col2:
            summary_length = st.selectbox("Length",
                ["Short (3-5 points)", "Medium (8-10 points)", "Detailed"],
                key="sum_length")
        with col3:
            language = st.selectbox("Output Language",
                ["English", "Hindi", "French", "Spanish", "German"],
                key="sum_lang")

        if st.button("✍️ Summarize", key="sum_text_btn") and text_input:
            with st.spinner("Summarizing..."):
                try:
                    from langchain_core.messages import HumanMessage, SystemMessage
                    llm = get_llm()

                    prompt = f"""Summarize the following text.
Style: {summary_style}
Length: {summary_length}
Output Language: {language}

Text to summarize:
{text_input}

Provide a clean, well-structured summary."""

                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown('<div class="card-title">📋 Summary</div>', unsafe_allow_html=True)
                    response_text = st.write_stream(
                        stream_response([HumanMessage(content=prompt)])
                    )
                    st.markdown('</div>', unsafe_allow_html=True)

                    # Word count stats
                    original_words = len(text_input.split())
                    summary_words  = len(response_text.split())
                    reduction      = round((1 - summary_words/original_words) * 100)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Original Words", f"{original_words:,}")
                    c2.metric("Summary Words", f"{summary_words:,}")
                    c3.metric("Reduction", f"{reduction}%")

                except Exception as e:
                    st.error(f"Error: {str(e)}")

    with tab2:
        uploaded = st.file_uploader("Upload PDF or Word document",
                                    type=['pdf', 'docx'],
                                    key="sum_upload")
        if uploaded:
            with st.spinner("Extracting text from document..."):
                try:
                    text = ""
                    if uploaded.name.endswith('.pdf'):
                        import fitz
                        doc = fitz.open(stream=uploaded.read(), filetype="pdf")
                        for page in doc:
                            text += page.get_text()
                    elif uploaded.name.endswith('.docx'):
                        from docx import Document
                        doc = Document(uploaded)
                        text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

                    st.success(f"Extracted {len(text.split()):,} words from {uploaded.name}")
                    st.session_state['doc_text_summarizer'] = text

                except Exception as e:
                    st.error(f"Extraction error: {str(e)}")

        if 'doc_text_summarizer' in st.session_state:
            sum_style_doc = st.selectbox("Summary Style",
                ["Bullet Points", "Executive Summary", "Paragraph"],
                key="sum_doc_style")

            if st.button("✍️ Summarize Document", key="sum_doc_btn"):
                with st.spinner("Summarizing document..."):
                    try:
                        from langchain_core.messages import HumanMessage
                        from langchain_classic.text_splitter import RecursiveCharacterTextSplitter

                        llm  = get_llm()
                        text = st.session_state['doc_text_summarizer']

                        # Chunk if too long
                        splitter = RecursiveCharacterTextSplitter(
                            chunk_size=8000, chunk_overlap=500)
                        chunks = splitter.split_text(text)

                        if len(chunks) == 1:
                            prompt  = f"Summarize this document in {sum_style_doc} format:\n\n{text}"
                            st.markdown('<div class="card">', unsafe_allow_html=True)
                            st.markdown('<div class="card-title">📋 Document Summary</div>',
                                        unsafe_allow_html=True)
                            summary = st.write_stream(
                                stream_response([HumanMessage(content=prompt)])
                            )
                            st.markdown('</div>', unsafe_allow_html=True)
                        else:
                            # Map-reduce for long docs
                            chunk_summaries = []
                            prog = st.progress(0)
                            for i, chunk in enumerate(chunks):
                                r = llm.invoke([HumanMessage(
                                    content=f"Summarize this section briefly:\n\n{chunk}")])
                                chunk_summaries.append(r.content)
                                prog.progress((i+1)/len(chunks))

                            combined = "\n\n".join(chunk_summaries)
                            st.markdown('<div class="card">', unsafe_allow_html=True)
                            st.markdown('<div class="card-title">📋 Document Summary</div>',
                                        unsafe_allow_html=True)
                            summary = st.write_stream(stream_response([HumanMessage(
                                content=f"Combine these section summaries into one cohesive {sum_style_doc} summary:\n\n{combined}"
                            )]))
                            st.markdown('</div>', unsafe_allow_html=True)

                        st.markdown('<div class="card">', unsafe_allow_html=True)
                        st.markdown('<div class="card-title">📋 Document Summary</div>',
                                    unsafe_allow_html=True)
                        st.markdown(summary)
                        st.markdown('</div>', unsafe_allow_html=True)

                    except Exception as e:
                        st.error(f"Error: {str(e)}")


# ══════════════════════════════════════════════════════════════
# MODULE 3 — DOCUMENT CHAT (RAG)
# ══════════════════════════════════════════════════════════════

def module_document_chat():
    st.markdown('<div class="hero-title">📄 Document Chat (RAG)</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Upload a PDF or Word doc — ask any question and get answers from the document</div>',
                unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload your document (PDF or DOCX)",
                                type=['pdf', 'docx'],
                                key="rag_upload")

    if uploaded:
        if 'rag_vectorstore' not in st.session_state or \
           st.session_state.get('rag_filename') != uploaded.name:

            with st.spinner("Reading and indexing document — building vector store..."):
                try:
                    from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
                    from langchain_community.vectorstores import FAISS

                    # Extract text
                    text = ""
                    if uploaded.name.endswith('.pdf'):
                        import fitz
                        doc = fitz.open(stream=uploaded.read(), filetype="pdf")
                        for page in doc:
                            text += page.get_text()
                    elif uploaded.name.endswith('.docx'):
                        from docx import Document
                        doc = Document(uploaded)
                        text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

                    if not text.strip():
                        st.error("Could not extract text from document.")
                        return

                    # Chunk
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000, chunk_overlap=150)
                    chunks = splitter.split_text(text)

                    # Embed and store in FAISS
                    embeddings  = get_embeddings()
                    vectorstore = FAISS.from_texts(chunks, embeddings)

                    st.session_state['rag_vectorstore'] = vectorstore
                    st.session_state['rag_filename']    = uploaded.name
                    st.session_state['rag_chunks']      = len(chunks)
                    st.session_state['rag_history']     = []

                    st.success(f"Document indexed — {len(chunks)} chunks created from {uploaded.name}")

                except Exception as e:
                    st.error(f"Indexing error: {str(e)}")
                    return

        else:
            st.success(f"Document ready: {uploaded.name} ({st.session_state['rag_chunks']} chunks)")

        # Chat interface
        st.markdown("---")
        st.markdown("#### 💬 Ask questions about your document")

        # Display history
        for msg in st.session_state.get('rag_history', []):
            if msg['role'] == 'user':
                st.markdown(f'<div class="chat-user">👤 {msg["content"]}</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-ai">🤖 {msg["content"]}</div>',
                            unsafe_allow_html=True)

        question = st.text_input("Your question",
                                 placeholder="What is this document about? Summarize key points...",
                                 key="rag_question")

        col1, col2 = st.columns([1, 5])
        with col1:
            ask_btn = st.button("Ask", key="rag_ask_btn")
        with col2:
            if st.button("🗑️ Clear Chat", key="rag_clear"):
                st.session_state['rag_history'] = []
                st.rerun()

        if ask_btn and question:
            with st.spinner("Searching document and generating answer..."):
                try:
                    from langchain_core.messages import HumanMessage, SystemMessage

                    llm         = get_llm()
                    vectorstore = st.session_state['rag_vectorstore']

                    # Retrieve top relevant chunks
                    docs    = vectorstore.similarity_search(question, k=4)
                    context = "\n\n".join([d.page_content for d in docs])

                    messages = [
                        SystemMessage(content="""You are a helpful document assistant.
                        Answer questions based ONLY on the provided document context.
                        If the answer is not in the context, say so clearly.
                        Be precise and cite relevant parts of the document."""),
                        HumanMessage(content=f"Document context:\n{context}\n\nQuestion: {question}")
                    ]
                    st.session_state['rag_history'].append(
                        {'role': 'user', 'content': question})

                    with st.chat_message("assistant"):
                        response_text = st.write_stream(stream_response(messages))

                    st.session_state['rag_history'].append(
                        {'role': 'ai', 'content': response_text})

                    st.rerun()

                except Exception as e:
                    st.error(f"Error: {str(e)}")


# ══════════════════════════════════════════════════════════════
# MODULE 4 — AI CHATBOT
# ══════════════════════════════════════════════════════════════

def module_chatbot():
    st.markdown('<div class="hero-title">🧠 AI Chatbot</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">General purpose AI assistant with full conversation memory</div>',
                unsafe_allow_html=True)

    # System prompt selector
    persona = st.selectbox("Assistant Persona", [
        "General Assistant",
        "Data Science Mentor",
        "JDE ERP Expert",
        "Python Code Helper",
        "Business Analyst"
    ], key="chat_persona")

    personas = {
        "General Assistant"  : "You are a helpful, friendly, and knowledgeable AI assistant.",
        "Data Science Mentor": """You are an expert Data Science mentor with deep knowledge of
            Python, ML, deep learning, NLP, LangChain, and MLOps. Give practical,
            code-focused guidance.""",
        "JDE ERP Expert"     : """You are a JD Edwards EnterpriseOne expert with deep knowledge
            of F42119, P4210, supply chain, manufacturing modules, and ERP best practices.""",
        "Python Code Helper" : """You are an expert Python developer. Always provide clean,
            well-commented code with explanations. Point out best practices.""",
        "Business Analyst"   : """You are a senior business analyst. Help structure requirements,
            create user stories, and translate business needs into technical specifications."""
    }

    if 'chat_history' not in st.session_state:
        st.session_state['chat_history'] = []
    if 'chat_persona_prev' not in st.session_state:
        st.session_state['chat_persona_prev'] = persona

    # Reset history if persona changes
    if st.session_state['chat_persona_prev'] != persona:
        st.session_state['chat_history'] = []
        st.session_state['chat_persona_prev'] = persona

    # Display chat history
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state['chat_history']:
            if msg['role'] == 'user':
                st.markdown(f'<div class="chat-user">👤 You</div>', unsafe_allow_html=True)
                st.markdown(msg["content"])
            else:
                st.markdown(f'<div class="chat-ai">🤖 Assistant</div>', unsafe_allow_html=True)
                st.markdown(msg["content"])

    st.markdown("---")
    user_input = st.text_input("Type your message",
                               placeholder="Ask me anything...",
                               key="chat_input")

    col1, col2 = st.columns([1, 5])
    with col1:
        send_btn = st.button("Send", key="chat_send")
    with col2:
        if st.button("🗑️ Clear Chat", key="chat_clear"):
            st.session_state['chat_history'] = []
            st.rerun()

    if send_btn and user_input:
        with st.spinner("Thinking..."):
            try:
                from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

                llm = get_llm()

                # Build message history for context
                messages = [SystemMessage(content=personas[persona])]
                for msg in st.session_state['chat_history'][-10:]:  # last 10 turns
                    if msg['role'] == 'user':
                        messages.append(HumanMessage(content=msg['content']))
                    else:
                        messages.append(AIMessage(content=msg['content']))
                messages.append(HumanMessage(content=user_input))

                st.session_state['chat_history'].append(
                    {'role': 'user', 'content': user_input})

                with st.chat_message("assistant"):
                    response_text = st.write_stream(stream_response(messages))

                st.session_state['chat_history'].append(
                    {'role': 'ai', 'content': response_text})

                st.rerun()

            except Exception as e:
                st.error(f"Error: {str(e)}")


# ══════════════════════════════════════════════════════════════
# MODULE 5 — CSV ANALYST
# ══════════════════════════════════════════════════════════════

def module_csv_analyst():
    st.markdown('<div class="hero-title">📊 CSV Analyst</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Upload any CSV — ask questions in plain English and get data insights</div>',
                unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV file", type=['csv'], key="csv_upload")

    if uploaded:
        import pandas as pd
        df = pd.read_csv(uploaded)
        st.session_state['csv_df'] = df

        st.markdown(f"**Loaded:** {uploaded.name} — {df.shape[0]:,} rows × {df.shape[1]} columns")

        # Data preview
        with st.expander("👁️ Preview Data", expanded=True):
            st.dataframe(df.head(10), use_container_width=True)

        with st.expander("📊 Data Info"):
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Column Types:**")
                st.dataframe(df.dtypes.reset_index().rename(
                    columns={'index': 'Column', 0: 'Type'}))
            with col2:
                st.write("**Null Values:**")
                nulls = df.isnull().sum().reset_index()
                nulls.columns = ['Column', 'Null Count']
                st.dataframe(nulls[nulls['Null Count'] > 0] if nulls['Null Count'].sum() > 0
                             else pd.DataFrame({'Message': ['No null values found']}))

        st.markdown("---")
        st.markdown("#### 💬 Ask questions about your data")

        # Quick question suggestions
        st.markdown("**Quick questions:**")
        q_cols = st.columns(4)
        quick_qs = [
            "What are the key insights from this data?",
            "Which columns have the most variation?",
            "Summarize the statistics of numeric columns",
            "Are there any anomalies or outliers?"
        ]
        for i, q in enumerate(quick_qs):
            with q_cols[i]:
                if st.button(q[:30]+"...", key=f"quick_q_{i}"):
                    st.session_state['csv_question'] = q

        if 'csv_question' not in st.session_state:
            st.session_state['csv_question'] = ''

        question = st.text_input("Or type your own question",
                                 placeholder="e.g. What is the total revenue by month?",
                                 key="csv_question")

        if st.button("📊 Analyse", key="csv_analyse_btn") and question:
            with st.spinner("Analysing your data..."):
                try:
                    from langchain_core.messages import HumanMessage, SystemMessage
                    import pandas as pd

                    llm = get_llm()
                    df  = st.session_state['csv_df']

                    # Build data context
                    data_context = f"""
Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns
Columns: {list(df.columns)}
Data types: {df.dtypes.to_dict()}
First 5 rows:
{df.head().to_string()}
Statistical summary:
{df.describe().to_string()}
Null counts: {df.isnull().sum().to_dict()}
"""
                    messages = [
                        SystemMessage(content="""You are an expert data analyst.
                        Answer questions about the dataset accurately.
                        If calculation is needed, show the logic.
                        Format numbers clearly. Use bullet points for multiple insights."""),
                        HumanMessage(content=f"Dataset info:\n{data_context}\n\nQuestion: {question}")
                    ]
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown('<div class="card-title">📊 Analysis Result</div>',
                                unsafe_allow_html=True)
                    st.write_stream(stream_response(messages))
                    st.markdown('</div>', unsafe_allow_html=True)

                    

                except Exception as e:
                    st.error(f"Error: {str(e)}")


# ══════════════════════════════════════════════════════════════
# MODULE 6 — TEXT TRANSLATOR
# ══════════════════════════════════════════════════════════════

def module_translator():
    st.markdown('<div class="hero-title">🔄 Text Translator</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Translate text between 20+ languages using Gemini</div>',
                unsafe_allow_html=True)

    LANGUAGES = [
        "English", "Hindi", "French", "Spanish", "German",
        "Italian", "Portuguese", "Russian", "Japanese", "Korean",
        "Chinese (Simplified)", "Arabic", "Turkish", "Dutch",
        "Polish", "Swedish", "Thai", "Vietnamese", "Lao", "Indonesian"
    ]

    col1, col2, col3 = st.columns([2, 1, 2])
    with col1:
        source_lang = st.selectbox("From", ["Auto Detect"] + LANGUAGES, key="trans_from")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        swap = st.button("⇄ Swap", key="trans_swap")
    with col3:
        target_lang = st.selectbox("To", LANGUAGES, index=1, key="trans_to")

    # Swap languages
    if swap:
        if source_lang != "Auto Detect":
            src_idx = LANGUAGES.index(source_lang) + 1 if source_lang in LANGUAGES else 0
            tgt_idx = LANGUAGES.index(target_lang)
            st.session_state['trans_from'] = LANGUAGES[tgt_idx]
            st.session_state['trans_to']   = LANGUAGES[src_idx] if src_idx > 0 else LANGUAGES[0]
            st.rerun()

    text_input = st.text_area("Text to translate",
                              height=180,
                              placeholder="Enter text to translate...",
                              key="trans_input")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        tone = st.selectbox("Tone", ["Formal", "Casual", "Professional"], key="trans_tone")
    with col_b:
        preserve_format = st.checkbox("Preserve formatting", value=True, key="trans_format")
    with col_c:
        explain = st.checkbox("Show translation notes", value=False, key="trans_explain")

    if st.button("🔄 Translate", key="trans_btn") and text_input:
        with st.spinner("Translating..."):
            try:
                from langchain_core.messages import HumanMessage, SystemMessage

                llm = get_llm()

                src = source_lang if source_lang != "Auto Detect" else "auto-detected language"
                prompt = f"""Translate the following text from {src} to {target_lang}.
Tone: {tone}
{'Preserve the original formatting (bullet points, paragraphs, etc.)' if preserve_format else ''}
{'After the translation, add a brief "Translation Notes" section explaining any cultural nuances or translation choices.' if explain else ''}

Text to translate:
{text_input}

Provide only the translation{' and notes' if explain else ''}, no preamble."""

                messages_trans = [
                    SystemMessage(content="You are an expert multilingual translator with cultural knowledge."),
                    HumanMessage(content=prompt)
                ]

                col_left, col_right = st.columns(2)
                with col_left:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown(f'<div class="card-title">📝 Original ({source_lang})</div>',
                                unsafe_allow_html=True)
                    st.markdown(f'<div class="result-box">{text_input}</div>',
                                unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                with col_right:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown(f'<div class="card-title">🌐 Translation ({target_lang})</div>',
                                unsafe_allow_html=True)
                    response_text = st.write_stream(stream_response(messages_trans))
                    st.markdown('</div>', unsafe_allow_html=True)

                st.code(response_text, language=None)

            except Exception as e:
                st.error(f"Error: {str(e)}")


# ══════════════════════════════════════════════════════════════
# MODULE 7 — CODE EXPLAINER (Python / SQL)
# ══════════════════════════════════════════════════════════════

def module_code_explainer():
    st.markdown('<div class="hero-title">💻 Code Explainer</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Paste Python or SQL code — get a line-by-line explanation, optimisation tips, and detected issues</div>',
                unsafe_allow_html=True)

    # Language selector
    col1, col2, col3 = st.columns(3)
    with col1:
        language = st.selectbox(
            "Language",
            ["Python", "SQL", "Auto Detect"],
            key="ce_language"
        )
    with col2:
        explanation_level = st.selectbox(
            "Explanation Level",
            ["Beginner", "Intermediate", "Expert"],
            key="ce_level"
        )
    with col3:
        mode = st.selectbox(
            "Mode",
            [
                "Explain Line by Line",
                "High-Level Summary",
                "Find Bugs & Issues",
                "Optimise & Improve",
                "Convert Python ↔ SQL"
            ],
            key="ce_mode"
        )

    # Code input
    code_input = st.text_area(
        "Paste your code here",
        height=300,
        placeholder="""-- SQL Example:
SELECT customer_id, SUM(amount) as total
FROM orders
WHERE status = 'completed'
GROUP BY customer_id
HAVING SUM(amount) > 1000
ORDER BY total DESC;

# Python Example:
df.groupby('customer_id')['amount']
  .sum()
  .reset_index()
  .query('amount > 1000')
  .sort_values('amount', ascending=False)""",
        key="ce_code_input"
    )

    # Additional options
    col_a, col_b = st.columns(2)
    with col_a:
        show_best_practices = st.checkbox(
            "Include best practices",
            value=True,
            key="ce_best_practices"
        )
    with col_b:
        show_example = st.checkbox(
            "Show improved version",
            value=True,
            key="ce_example"
        )

    if st.button("💻 Explain Code", key="ce_btn") and code_input:
        with st.spinner("Analysing your code..."):
            try:
                from langchain_core.messages import HumanMessage, SystemMessage

                # Build dynamic prompt based on mode
                mode_prompts = {
                    "Explain Line by Line": f"""Explain the following {language} code line by line.
For each line or logical block:
- State what it does in plain English
- Explain WHY it's written this way
- Note any important concepts used
Explanation level: {explanation_level}
{'Include relevant best practices where applicable.' if show_best_practices else ''}
{'At the end, show an improved/cleaner version of the code with comments.' if show_example else ''}""",

                    "High-Level Summary": f"""Provide a high-level explanation of this {language} code.
Cover:
1. What the code does overall (in 2-3 sentences)
2. Key components and their purpose
3. Input → Process → Output flow
4. Any important assumptions or dependencies
Explanation level: {explanation_level}
{'Include best practices and patterns used.' if show_best_practices else ''}""",

                    "Find Bugs & Issues": f"""Analyse this {language} code for bugs, issues, and potential problems.
Check for:
1. Syntax errors or logical bugs
2. Performance issues (N+1 queries, missing indexes for SQL / inefficient loops for Python)
3. Security vulnerabilities (SQL injection, hardcoded credentials etc.)
4. Edge cases not handled (null values, empty datasets, division by zero)
5. Code smell or maintainability issues
For each issue found: state the problem, explain why it's an issue, and provide the fix.
{'Show the corrected version of the full code at the end.' if show_example else ''}""",

                    "Optimise & Improve": f"""Analyse and optimise this {language} code.
Provide:
1. Current performance assessment
2. Specific optimisation opportunities with explanation
3. Rewritten optimised version with comments explaining each change
4. Before vs After comparison of what improved and why
Explanation level: {explanation_level}
{'Include industry best practices applied in the optimisation.' if show_best_practices else ''}""",

                    "Convert Python ↔ SQL": f"""Convert the following code between Python (Pandas) and SQL.
If input is SQL → convert to Python Pandas equivalent
If input is Python → convert to SQL equivalent
Provide:
1. The converted code (clean and well-commented)
2. Side-by-side comparison showing corresponding operations
3. Notes on any differences in behaviour or edge cases to watch out for
4. Performance considerations (when to use SQL vs Pandas)"""
                }

                system_prompt = f"""You are an expert {language} developer and data engineer
with deep knowledge of software best practices, query optimisation,
and clean code principles. You explain code clearly at a {explanation_level} level.
Use markdown formatting — code blocks for code, bullet points for lists."""

                prompt = f"""{mode_prompts[mode]}

Code to analyse:
````{language.lower() if language != 'Auto Detect' else ''}
{code_input}
```"""

                messages = [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=prompt)
                ]

                # ── Output tabs ──────────────────────────────
                tab1, tab2 = st.tabs(["📋 Explanation", "📝 Your Code"])

                with tab2:
                    st.code(code_input,
                            language='python' if 'Python' in language else 'sql')

                with tab1:
                    st.markdown(f"**Mode:** `{mode}` | **Level:** `{explanation_level}` | **Language:** `{language}`")
                    st.markdown("---")
                    # Streaming response
                    response_text = st.write_stream(stream_response(messages))

                    # Save to session for history
                    if 'ce_history' not in st.session_state:
                        st.session_state['ce_history'] = []
                    st.session_state['ce_history'].append({
                        'code'    : code_input,
                        'mode'    : mode,
                        'language': language,
                        'response': response_text
                    })

            except Exception as e:
                st.error(f"Error: {str(e)}")

    # ── Previous explanations history ──────────────────────
    if st.session_state.get('ce_history'):
        st.markdown("---")
        with st.expander(f"📚 Previous Explanations ({len(st.session_state['ce_history'])})"):
            for i, item in enumerate(reversed(st.session_state['ce_history'])):
                st.markdown(f"**#{len(st.session_state['ce_history'])-i} — {item['mode']} ({item['language']})**")
                with st.expander("View code"):
                    st.code(item['code'],
                            language='python' if 'Python' in item['language'] else 'sql')
                st.markdown(item['response'])
                st.markdown("---")

        if st.button("🗑️ Clear History", key="ce_clear"):
            st.session_state['ce_history'] = []
            st.rerun()


# ══════════════════════════════════════════════════════════════
# MODULE 8 — IMAGE DESCRIPTION
# ══════════════════════════════════════════════════════════════

def module_image_description():
    st.markdown('<div class="hero-title">🖼️ Image Description</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Upload any image — Gemini Vision analyses and describes what it sees in detail</div>',
                unsafe_allow_html=True)

    # Mode and options
    col1, col2, col3 = st.columns(3)
    with col1:
        mode = st.selectbox(
            "Analysis Mode",
            [
                "General Description",
                "Detailed Analysis",
                "Extract Text (OCR)",
                "Identify Objects",
                "Analyse Chart / Graph",
                "Custom Question"
            ],
            key="img_mode"
        )
    with col2:
        detail_level = st.selectbox(
            "Detail Level",
            ["Brief", "Standard", "Comprehensive"],
            key="img_detail"
        )
    with col3:
        output_lang = st.selectbox(
            "Output Language",
            ["English", "Hindi", "French", "Spanish", "German", "Lao"],
            key="img_lang"
        )

    # Custom question (only shown in Custom Question mode)
    custom_question = ""
    if mode == "Custom Question":
        custom_question = st.text_input(
            "Your question about the image",
            placeholder="e.g. What is the trend shown in this chart? What products are visible?",
            key="img_custom_q"
        )

    # Image upload
    uploaded_img = st.file_uploader(
        "Upload an image",
        type=['jpg', 'jpeg', 'png', 'webp', 'gif'],
        key="img_upload",
        help="Supports JPG, PNG, WEBP, GIF"
    )

    # URL input as alternative
    st.markdown("**Or provide an image URL:**")
    img_url = st.text_input(
        "Image URL",
        placeholder="https://example.com/image.jpg",
        key="img_url",
        label_visibility="collapsed"
    )

    if uploaded_img or img_url:
        # Display the image
        col_img, col_btn = st.columns([3, 1])
        with col_img:
            if uploaded_img:
                st.image(uploaded_img, caption=uploaded_img.name,
                         use_container_width=True)
            else:
                try:
                    st.image(img_url, caption="Image from URL",
                             use_container_width=True)
                except:
                    st.error("Could not load image from URL.")
                    return

        with col_btn:
            st.markdown("<br><br>", unsafe_allow_html=True)
            analyse_btn = st.button("🔍 Analyse Image", key="img_analyse_btn")

        if analyse_btn:
            with st.spinner("Gemini Vision is analysing your image..."):
                try:
                    import base64
                    from langchain_core.messages import HumanMessage

                    # Build mode-specific prompts
                    mode_prompts = {
                        "General Description": f"""Describe this image in a {detail_level.lower()} way.
Cover: main subject, setting/background, colors, mood, and any notable elements.
Output in {output_lang}.""",

                        "Detailed Analysis": f"""Provide a comprehensive {detail_level.lower()} analysis of this image.
Cover:
1. Main subject and focus
2. Background and setting
3. Colors, lighting, and composition
4. Objects and people present
5. Mood, tone, and atmosphere
6. Any text visible in the image
7. Interesting or unusual details
Output in {output_lang}.""",

                        "Extract Text (OCR)": f"""Extract ALL text visible in this image exactly as it appears.
Preserve formatting where possible (tables, lists, paragraphs).
If no text is found, say so clearly.
Output in {output_lang}.""",

                        "Identify Objects": f"""Identify and list all objects, items, and elements visible in this image.
For each object:
- Name the object
- Location in the image (top-left, center, background etc.)
- Estimated quantity if multiple
- Any notable characteristics
Format as a structured list.
Output in {output_lang}.""",

                        "Analyse Chart / Graph": f"""This image appears to contain a chart, graph, or data visualization.
Provide a {detail_level.lower()} analysis covering:
1. Chart type (bar, line, pie, scatter etc.)
2. Title and axis labels if visible
3. Key data points and values
4. Main trends, patterns, or insights
5. Any anomalies or notable observations
6. Overall conclusion or takeaway
Output in {output_lang}.""",

                        "Custom Question": f"""{custom_question}
Provide a {detail_level.lower()} answer based on what you see in the image.
Output in {output_lang}."""
                    }

                    prompt_text = mode_prompts.get(mode, mode_prompts["General Description"])

                    # Prepare image content for Gemini Vision
                    if uploaded_img:
                        # Read and encode image as base64
                        img_bytes   = uploaded_img.read()
                        img_base64  = base64.b64encode(img_bytes).decode('utf-8')
                        ext         = uploaded_img.name.split('.')[-1].lower()
                        mime_map    = {
                            'jpg' : 'image/jpeg',
                            'jpeg': 'image/jpeg',
                            'png' : 'image/png',
                            'webp': 'image/webp',
                            'gif' : 'image/gif'
                        }
                        mime_type = mime_map.get(ext, 'image/jpeg')

                        # LangChain multimodal message with base64 image
                        message = HumanMessage(content=[
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime_type};base64,{img_base64}"
                                }
                            },
                            {
                                "type": "text",
                                "text": prompt_text
                            }
                        ])
                    else:
                        # URL-based image
                        message = HumanMessage(content=[
                            {
                                "type": "image_url",
                                "image_url": {"url": img_url}
                            },
                            {
                                "type": "text",
                                "text": prompt_text
                            }
                        ])

                    # Use vision-capable model
                    from langchain_google_genai import ChatGoogleGenerativeAI
                    vision_llm = ChatGoogleGenerativeAI(
                        model="gemini-2.0-flash",
                        google_api_key=os.getenv("GOOGLE_API_KEY"),
                        temperature=0.3,
                        streaming=True
                    )

                    # Display results
                    st.markdown("---")
                    st.markdown(f"**Mode:** `{mode}` | **Detail:** `{detail_level}` | **Language:** `{output_lang}`")
                    st.markdown("---")

                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown('<div class="card-title">🖼️ Analysis Result</div>',
                                unsafe_allow_html=True)

                    # Stream response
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

                    response_text = st.write_stream(stream_vision(message))
                    st.markdown('</div>', unsafe_allow_html=True)

                    # Save to history
                    if 'img_history' not in st.session_state:
                        st.session_state['img_history'] = []
                    st.session_state['img_history'].append({
                        'mode'    : mode,
                        'language': output_lang,
                        'response': response_text,
                        'filename': uploaded_img.name if uploaded_img else img_url
                    })

                    # Download result
                    st.download_button(
                        label="⬇️ Download Analysis",
                        data=response_text,
                        file_name=f"image_analysis_{mode.replace(' ','_').lower()}.txt",
                        mime="text/plain"
                    )

                except Exception as e:
                    st.error(f"Error: {str(e)}")

    # ── History ───────────────────────────────────────────────
    if st.session_state.get('img_history'):
        st.markdown("---")
        with st.expander(f"📚 Previous Analyses ({len(st.session_state['img_history'])})"):
            for i, item in enumerate(reversed(st.session_state['img_history'])):
                st.markdown(f"**#{len(st.session_state['img_history'])-i} — {item['mode']} | {item['filename']}**")
                st.markdown(item['response'])
                st.markdown("---")

        if st.button("🗑️ Clear History", key="img_clear"):
            st.session_state['img_history'] = []
            st.rerun()


# ══════════════════════════════════════════════════════════════
# SIDEBAR NAVIGATION
# ══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <div style='font-size:2rem;'>🧠</div>
        <div style='font-size:1.1rem; font-weight:800; color:#FFFFFF;'>GenAI Multi-Tool</div>
        <div style='font-size:0.75rem; color:#475569;'>Powered by Gemini + LangChain</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📦 Modules")

    module = st.radio(
        "Select Module",
        options=[
            "🔍 Web Researcher",
            "✍️ Summarizer",
            "📄 Document Chat (RAG)",
            "🧠 AI Chatbot",
            "📊 CSV Analyst",
            "🔄 Text Translator",
            "💻 Code Explainer",
            "🖼️ Image Description"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    # API key status
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        st.success("✅ Gemini API Connected")
    else:
        st.error("❌ GOOGLE_API_KEY not found in .env")
        st.info("Add your key to .env file:\nGOOGLE_API_KEY=your_key_here")

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.72rem; color:#475569; line-height:1.6;'>
    <b>Tech Stack</b><br>
    🔷 Google Gemini 3.5 Flash<br>
    🔷 LangChain<br>
    🔷 FAISS Vector Store<br>
    🔷 DuckDuckGo Search<br>
    🔷 Streamlit<br><br>
    <b>Author</b><br>
    Bikashics<br>
    IBM India → Data Science
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# ROUTER
# ══════════════════════════════════════════════════════════════

if "🔍 Web Researcher"      in module: module_web_researcher()
elif "✍️ Summarizer"        in module: module_summarizer()
elif "📄 Document Chat"     in module: module_document_chat()
elif "🧠 AI Chatbot"        in module: module_chatbot()
elif "📊 CSV Analyst"       in module: module_csv_analyst()
elif "🔄 Text Translator"   in module: module_translator()
elif "💻 Code Explainer"    in module: module_code_explainer()
elif "🖼️ Image Description" in module: module_image_description()