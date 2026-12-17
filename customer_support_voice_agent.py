from typing import List, Dict, Optional
import os
from firecrawl import FirecrawlApp
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams
from fastembed import TextEmbedding
from openai import AsyncOpenAI
import edge_tts
import tempfile
import uuid
from datetime import datetime
import time
import streamlit as st
from dotenv import load_dotenv
import asyncio

load_dotenv()

def init_session_state():
    defaults = {
        "initialized": False,
        "firecrawl_api_key": "",
        "groq_api_key": "",
        "doc_url": "",
        "setup_complete": False,
        "client": None,
        "embedding_model": None,
        "selected_voice": "en-US-AriaNeural",
        "last_query": "",
        "last_result": None
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def sidebar_config():
    with st.sidebar:
        st.title("🔑 Configuration")
        st.markdown("---")
        
        st.session_state.firecrawl_api_key = st.text_input(
            "Firecrawl API Key",
            value=st.session_state.firecrawl_api_key,
            type="password"
        )
        st.session_state.groq_api_key = st.text_input(
            "Groq API Key (Free)",
            value=st.session_state.groq_api_key,
            type="password",
            help="Get a free key at https://console.groq.com"
        )
        
        st.markdown("---")
        st.session_state.doc_url = st.text_input(
            "Documentation URL",
            value=st.session_state.doc_url,
            placeholder="https://docs.streamlit.io/get-started/installation"
        )
        
        st.markdown("---")
        st.markdown("### 🎤 Voice Settings (Free Edge-TTS)")
        voices = [
            "en-US-AriaNeural",
            "en-US-GuyNeural",
            "en-US-JennyNeural",
            "en-GB-SoniaNeural",
            "en-IN-NeerjaNeural",
            "en-IN-PrabhatNeural"
        ]
        st.session_state.selected_voice = st.selectbox(
            "Select Voice",
            options=voices,
            index=voices.index(st.session_state.selected_voice),
            help="Choose a free neural voice for the audio response"
        )
        
        if st.button("Initialize System", type="primary"):
            if all([
                st.session_state.firecrawl_api_key,
                st.session_state.groq_api_key,
                st.session_state.doc_url
            ]):
                progress_placeholder = st.empty()
                with progress_placeholder.container():
                    try:
                        st.markdown("🔄 Setting up local Qdrant database...")
                        client, embedding_model = setup_qdrant_collection()
                        st.session_state.client = client
                        st.session_state.embedding_model = embedding_model
                        st.markdown("✅ Local Qdrant setup complete!")
                        
                        st.markdown("🔄 Crawling documentation pages...")
                        pages = crawl_documentation(
                            st.session_state.firecrawl_api_key,
                            st.session_state.doc_url
                        )
                        st.markdown(f"✅ Crawled {len(pages)} documentation pages!")
                        
                        store_embeddings(
                            client,
                            embedding_model,
                            pages,
                            "docs_embeddings"
                        )
                        
                        st.session_state.setup_complete = True
                        st.success("✅ System initialized successfully!")
                        
                    except Exception as e:
                        st.error(f"Error during setup: {str(e)}")
            else:
                st.error("Please fill in all the required fields!")

def setup_qdrant_collection(collection_name: str = "docs_embeddings"):
    if st.session_state.get("client") is not None:
        client = st.session_state.client
    else:
        client = QdrantClient(path="./qdrant_local_db")
    
    if st.session_state.get("embedding_model") is not None:
        embedding_model = st.session_state.embedding_model
    else:
        embedding_model = TextEmbedding()
        
    test_embedding = list(embedding_model.embed(["test"]))[0]
    embedding_dim = len(test_embedding)
    
    try:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE)
        )
    except Exception as e:
        if "already exists" not in str(e):
            raise e
    
    return client, embedding_model

def crawl_documentation(firecrawl_api_key: str, url: str, output_dir: Optional[str] = None):
    firecrawl = FirecrawlApp(api_key=firecrawl_api_key)
    pages = []
    
    url = url.strip().strip("[]")
    st.caption(f"Crawling: `{url}`")
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    response = firecrawl.crawl_url(
        url,
        params={
            'limit': 5,
            'scrapeOptions': {
                'formats': ['markdown', 'html']
            }
        }
    )
    
    while True:
        for page in response.get('data', []):
            content = page.get('markdown') or page.get('html', '')
            metadata = page.get('metadata', {})
            source_url = metadata.get('sourceURL', '')
            
            if output_dir and content:
                filename = f"{uuid.uuid4()}.md"
                filepath = os.path.join(output_dir, filename)
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(content)
            
            pages.append({
                "content": content,
                "url": source_url,
                "metadata": {
                    "title": metadata.get('title', ''),
                    "description": metadata.get('description', ''),
                    "language": metadata.get('language', 'en'),
                    "crawl_date": datetime.now().isoformat()
                }
            })
        
        next_url = response.get('next')
        if not next_url:
            break
            
        response = firecrawl.get(next_url)
        time.sleep(1)
    
    return pages

def store_embeddings(client: QdrantClient, embedding_model: TextEmbedding, pages: List[Dict], collection_name: str):
    for page in pages:
        content = page["content"]
        if not content or not content.strip():
            continue
        identity = f"url:{page['url']}" if page["url"] else f"content:{content}"
        embedding = list(embedding_model.embed([content]))[0]
        client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, identity)),
                    vector=embedding.tolist(),
                    payload={
                        "content": page["content"],
                        "url": page["url"],
                        **page["metadata"]
                    }
                )
            ]
        )

async def process_query(
    query: str,
    client: QdrantClient,
    embedding_model: TextEmbedding,
    collection_name: str,
    groq_api_key: str,
    voice: str
):
    try:
        query_embedding = list(embedding_model.embed([query]))[0]
        search_response = client.query_points(
            collection_name=collection_name,
            query=query_embedding.tolist(),
            limit=3,
            with_payload=True
        )
        
        search_results = search_response.points if hasattr(search_response, 'points') else []
        
        if not search_results:
            raise Exception("No relevant documents found in the vector database")
        
        context = "Based on the following documentation:\n\n"
        for result in search_results:
            payload = result.payload
            if not payload:
                continue
            url = payload.get('url', 'Unknown URL')
            content = payload.get('content', '')[:3000]
            context += f"From {url}:\n{content}\n\n"
        
        context += f"\nUser Question: {query}\n\n"
        context += "Please provide a clear, concise answer that can be easily spoken out loud. Avoid raw markdown symbols so it sounds natural."
        
        llm_client = AsyncOpenAI(
            api_key=groq_api_key,
            base_url="https://api.groq.com/openai/v1"
        )
        
        completion = await llm_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful documentation voice assistant. Give clear, concise, conversational answers based strictly on the provided documentation."
                },
                {"role": "user", "content": context}
            ]
        )
        
        processor_response = completion.choices[0].message.content
        
        temp_dir = tempfile.gettempdir()
        audio_path = os.path.join(temp_dir, f"response_{uuid.uuid4()}.mp3")
        
        communicate = edge_tts.Communicate(processor_response, voice)
        await communicate.save(audio_path)
                
        return {
            "status": "success",
            "text_response": processor_response,
            "audio_path": audio_path,
            "sources": [r.payload.get("url", "Unknown URL") for r in search_results if r.payload],
            "query_details": {
                "vector_size": len(query_embedding),
                "results_found": len(search_results),
                "collection_name": collection_name
            }
        }
    
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "query": query
        }

def run_streamlit():
    st.set_page_config(
        page_title="Customer Support Voice Agent",
        page_icon="🎙️",
        layout="wide"
    )
    
    init_session_state()
    sidebar_config()
    
    st.title("🎙️ Customer Support Voice Agent")
    st.markdown("""
    Get free voice-powered answers to your documentation questions! Simply:
1. Configure your Firecrawl & Groq API keys in the sidebar
2. Enter the documentation URL you want to learn about
3. Ask your question below and get both text and voice responses
    """)
    
    query = st.text_input(
        "What would you like to know about the documentation?",
        placeholder="e.g., How do I install Streamlit?",
        disabled=not st.session_state.setup_complete
    )
    
    if query and st.session_state.setup_complete:
        if query != st.session_state.last_query:
            with st.status("Processing your query...", expanded=True) as status:
                try:
                    st.markdown("🔄 Searching documentation and generating response...")
                    result = asyncio.run(process_query(
                        query,
                        st.session_state.client,
                        st.session_state.embedding_model,
                        "docs_embeddings",
                        st.session_state.groq_api_key,
                        st.session_state.selected_voice
                    ))
                    
                    if result["status"] == "success":
                        status.update(label="✅ Query processed!", state="complete", expanded=False)
                        st.session_state.last_query = query
                        st.session_state.last_result = result
                    else:
                        status.update(label="❌ Error processing query", state="error")
                        st.error(f"Error: {result.get('error', 'Unknown error occurred')}")
                        st.session_state.last_result = None
                        
                except Exception as e:
                    status.update(label="❌ Error processing query", state="error")
                    st.error(f"Error processing query: {str(e)}")
                    st.session_state.last_result = None

        result = st.session_state.last_result
        if result and result.get("status") == "success":
            st.markdown("### Response:")
            st.write(result["text_response"])
            
            if "audio_path" in result and os.path.exists(result["audio_path"]):
                st.markdown(f"### 🔊 Audio Response (Voice: {st.session_state.selected_voice})")
                with open(result["audio_path"], "rb") as audio_file:
                    audio_bytes = audio_file.read()
                
                st.audio(audio_bytes, format="audio/mp3", autoplay=True)
                
                st.download_button(
                    label="📥 Download Audio Response",
                    data=audio_bytes,
                    file_name=f"voice_response_{st.session_state.selected_voice}.mp3",
                    mime="audio/mp3"
                )
            
            st.markdown("### Sources:")
            for source in result["sources"]:
                st.markdown(f"- {source}")
    
    elif not st.session_state.setup_complete:
        st.info("👈 Please configure the system using the sidebar first!")

if __name__ == "__main__":
    run_streamlit()