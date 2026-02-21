import streamlit as st
from dotenv import load_dotenv
import uuid
import subprocess
import tempfile
import os
from typing import Annotated, TypedDict, List
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
import google.cloud.speech as speech
import google.cloud.texttospeech as tts
from google.oauth2 import service_account

load_dotenv()  # Load environment variables from .env file

# --- 1. CONFIGURATION & STATE ---
class InterviewState(TypedDict):
    messages: Annotated[List, add_messages]
    hint_count: int
    problem_topic: str
    last_eval_result: str

llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    temperature=1,  # Required for extended thinking
    model_kwargs={"thinking": {"type": "ENABLED", "budget_tokens": 10000}}
)

# --- AUDIO UTILITIES ---
def transcribe_audio(audio_bytes: bytes) -> str:
    """Convert audio to text using Google Cloud Speech-to-Text."""
    try:
        client = speech.SpeechClient()
        audio = speech.RecognitionAudio(content=audio_bytes)
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            language_code="en-US",
        )
        response = client.recognize(config=config, audio=audio)
        transcript = " ".join([result.alternatives[0].transcript for result in response.results])
        return transcript if transcript else "[No speech detected]"
    except Exception as e:
        return f"[Transcription error: {str(e)}]"

def synthesize_speech(text: str) -> bytes:
    """Convert text to speech using Google Cloud Text-to-Speech."""
    try:
        client = tts.TextToSpeechClient()
        input_text = tts.SynthesisInput(text=text[:5000])  # Limit to 5000 chars
        voice = tts.VoiceSelectionParams(
            language_code="en-US",
            name="en-US-Studio-A"
        )
        audio_config = tts.AudioConfig(audio_encoding=tts.AudioEncoding.LINEAR16)
        response = client.synthesize_speech(input=input_text, voice=voice, audio_config=audio_config)
        return response.audio_content
    except Exception as e:
        st.error(f"TTS Error: {str(e)}")
        return b""

# --- 2. GRAPH NODES ---
def interviewer_node(state: InterviewState):
    """The Interviewer: Decides if it should give a hint, a problem, or feedback."""
    system_msg = SystemMessage(content=(
        f"You are a Senior SDE Interviewer. Topic: {state['problem_topic']}. "
        "1. Start with a LeetCode problem. "
        "2. If code is provided, give feedback on time/space complexity. "
        f"3. Internal Code Eval Result: {state.get('last_eval_result', 'N/A')}. "
        "Do not show raw error logs to the user unless they are stuck."
    ))
    response = llm.invoke([system_msg] + state["messages"])
    return {"messages": [response]}

def code_eval_node(state: InterviewState):
    """The Sandbox: Safely attempts to run user-provided code snippets."""
    last_msg = state["messages"][-1].content
    if "def " in last_msg:
        # Save code to a temp file and run it
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w") as tmp:
            tmp.write(last_msg)
            tmp.flush()
            try:
                # Basic syntax and execution check
                result = subprocess.run(["python3", tmp.name], capture_output=True, text=True, timeout=2)
                if result.returncode == 0:
                    status = "Code ran successfully."
                else:
                    status = f"Error: {result.stderr[:100]}"
            except Exception as e:
                status = f"Execution failed: {str(e)}"
        return {"last_eval_result": status}
    return {"last_eval_result": "No code detected."}

# --- 4. PROCESS INPUT FUNCTION ---
def process_input(prompt: str, topic: str, is_audio: bool = False):
    """Process user input and generate response."""
    with st.chat_message("assistant"):
        inputs = {
            "messages": [HumanMessage(content=prompt)],
            "problem_topic": topic,
            "hint_count": 0
        }
        result = graph.invoke(inputs)
        response_msg = result["messages"][-1]
        response = response_msg.content
        
        # Display thinking process if available
        if hasattr(response_msg, 'response_metadata') and response_msg.response_metadata:
            metadata = response_msg.response_metadata
            thinking_content = metadata.get('thinking', '')
            if thinking_content:
                with st.expander("💭 Show Thinking Process", expanded=False):
                    st.markdown(f"**Thinking:** {thinking_content}")
        
        st.markdown(response)
        
        # Generate audio response if in audio mode
        audio_data = None
        if is_audio:
            with st.spinner("Generating audio response..."):
                audio_data = synthesize_speech(response)
                if audio_data:
                    st.audio(audio_data, format="audio/wav")
        
        # Update state
        msg_obj = {"role": "assistant", "content": response}
        if audio_data:
            msg_obj["audio"] = audio_data
        st.session_state.messages.append(msg_obj)
        st.session_state.eval_status = result.get("last_eval_result", "N/A")

# --- 4. BUILD THE GRAPH ---
builder = StateGraph(InterviewState)
builder.add_node("interviewer", interviewer_node)
builder.add_node("evaluator", code_eval_node)

builder.add_edge(START, "interviewer")
builder.add_edge("interviewer", "evaluator")
builder.add_edge("evaluator", END)
graph = builder.compile()

# --- 5. STREAMLIT UI ---
st.set_page_config(page_title="uv AI Interviewer", layout="centered")
st.title("🤖 uv-Powered SDE Interviewer")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "eval_status" not in st.session_state:
    st.session_state.eval_status = ""

# Sidebar for Topic Selection
with st.sidebar:
    topic = st.selectbox("Select DSA Topic", ["Graphs", "Backtracking", "Linked Lists", "DP"])
    interview_mode = st.radio("Interview Mode", ["Text", "Audio"], horizontal=True)
    if st.button("Reset Session"):
        st.session_state.messages = []
        st.rerun()
    st.info(f"Last Eval: {st.session_state.eval_status}")

# Display Chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("audio") and interview_mode == "Audio":
            st.audio(msg["audio"], format="audio/wav")

# User Input - Text or Audio
if interview_mode == "Text":
    if prompt := st.chat_input("Type your code or answer here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        process_input(prompt, topic)
else:  # Audio mode
    st.subheader("🎤 Audio Interview")
    audio_data = st.audio_input("Record your answer (click the mic button):")
    
    if audio_data:
        with st.spinner("Transcribing audio..."):
            transcript = transcribe_audio(audio_data.getvalue())
        
        st.write(f"**Transcribed:** {transcript}")
        
        if st.button("Submit Answer"):
            st.session_state.messages.append({"role": "user", "content": transcript})
            with st.chat_message("user"):
                st.markdown(transcript)
            
            process_input(transcript, topic, is_audio=True)