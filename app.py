import streamlit as st
from agent import agent
from rag import SimpleRAG
from langchain_core.messages import HumanMessage
import os
from datetime import datetime

# Page config
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main app background */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Title */
    .main-title {
        background: linear-gradient(45deg, #fff, #f0f0f0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 20px;
    }
    
    /* Chat messages */
    .chat-message {
        padding: 15px 20px;
        border-radius: 15px;
        margin: 10px 0;
        animation: slideIn 0.3s ease;
        font-size: 15px;
        line-height: 1.5;
    }
    
    .user-message {
        background: #ffffff;
        color: #1a1a1a;
        margin-left: 20%;
        border: 2px solid #667eea;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .bot-message {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        color: #ffffff;
        margin-right: 20%;
        border: 2px solid rgba(255,255,255,0.3);
        box-shadow: 0 2px 10px rgba(0,0,0,0.2);
    }
    
    @keyframes slideIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* ===== CHAT INPUT - CRITICAL FIX ===== */
    
    /* Main chat input container */
    div[data-testid="stChatInputContainer"] {
        background: transparent !important;
        border: none !important;
    }
    
    /* Input wrapper */
    div[data-testid="stChatInput"] {
        background: white !important;
        border-radius: 25px !important;
        border: 3px solid #667eea !important;
        padding: 5px !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3) !important;
    }
    
    /* Textarea itself */
    div[data-testid="stChatInput"] textarea {
        background-color: white !important;
        color: #1a1a1a !important;
        caret-color: #667eea !important;
        font-size: 16px !important;
        font-weight: 500 !important;
        padding: 10px 15px !important;
        border: none !important;
    }
    
    /* Placeholder text */
    div[data-testid="stChatInput"] textarea::placeholder {
        color: #999999 !important;
        opacity: 1 !important;
    }
    
    /* Focus state */
    div[data-testid="stChatInput"]:focus-within {
        border-color: #764ba2 !important;
        box-shadow: 0 4px 20px rgba(118, 75, 162, 0.4) !important;
    }
    
    /* Send button */
    button[data-testid="stChatInputSubmitButton"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 50% !important;
        width: 40px !important;
        height: 40px !important;
    }
    
    button[data-testid="stChatInputSubmitButton"]:hover {
        transform: scale(1.1) !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.5) !important;
    }
    
    /* ===== END CHAT INPUT FIX ===== */
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%) !important;
    }
    
    section[data-testid="stSidebar"] * {
        color: white !important;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 10px 30px;
        font-weight: 600;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 25px rgba(102, 126, 234, 0.5);
    }
    
    /* Hide branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'rag_system' not in st.session_state:
    st.session_state.rag_system = SimpleRAG()

if 'chat_sessions' not in st.session_state:
    st.session_state.chat_sessions = {'Default': []}

if 'current_session' not in st.session_state:
    st.session_state.current_session = 'Default'

# Header
st.markdown('<h1 class="main-title">🤖 AI Chatbot</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: white; font-size: 1.2rem;">Powered by LangChain & LangGraph</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## 💬 Chat Sessions")
    
    # New chat button
    if st.button("➕ New Chat", use_container_width=True):
        new_chat_name = f"Chat {len(st.session_state.chat_sessions) + 1}"
        st.session_state.chat_sessions[new_chat_name] = []
        st.session_state.current_session = new_chat_name
        st.session_state.messages = []
        st.rerun()
    
    # List all chats
    st.markdown("### 📋 Previous Chats")
    for chat_name in st.session_state.chat_sessions.keys():
        if st.button(f"💬 {chat_name}", key=chat_name, use_container_width=True):
            st.session_state.current_session = chat_name
            st.session_state.messages = st.session_state.chat_sessions[chat_name]
            st.rerun()
    
    st.markdown("---")
    
    # File upload
    st.markdown("## 📄 Upload PDF")
    uploaded_file = st.file_uploader("Upload a PDF for RAG", type=['pdf'])
    
    if uploaded_file:
        # Save file
        os.makedirs("data", exist_ok=True)
        file_path = os.path.join("data", uploaded_file.name)
        
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Load into RAG
        with st.spinner("Loading PDF..."):
            result = st.session_state.rag_system.load_pdf(file_path)
            st.success(result)
    
    st.markdown("---")
    
    # Mode selector
    st.markdown("## ⚙️ Mode")
    mode = st.radio("Select Mode", ["💬 Chat", "📚 RAG Query"])
    
    st.markdown("---")
    
    # Tools info
    st.markdown("## 🛠️ Available Tools")
    st.markdown("""
    - 🧮 **Calculator** - Solve math problems
    - 🔍 **DuckDuckGo Search** - Search the web
    """)

# Main chat area
st.markdown(f"### Current Chat: {st.session_state.current_session}")

# Display messages
for msg in st.session_state.messages:
    role = msg["role"]
    content = msg["content"]
    
    if role == "user":
        st.markdown(f'<div class="chat-message user-message">👤 You: {content}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-message bot-message">🤖 Bot: {content}</div>', unsafe_allow_html=True)

# Chat input
user_input = st.chat_input("Type your message...")

if user_input:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Get response based on mode
    with st.spinner("🤔 Thinking..."):
        if mode == "💬 Chat":
            # Use agent
            response = agent.invoke({
                "messages": [HumanMessage(content=user_input)]
            })
            bot_message = response["messages"][-1].content
        else:
            # Use RAG
            bot_message = st.session_state.rag_system.query(user_input)
    
    # Add bot message
    st.session_state.messages.append({"role": "bot", "content": bot_message})
    
    # Save to current session
    st.session_state.chat_sessions[st.session_state.current_session] = st.session_state.messages
    
    st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: white; padding: 20px;">
    <p>Made with ❤️ using LangChain, LangGraph & Streamlit</p>
</div>
""", unsafe_allow_html=True)