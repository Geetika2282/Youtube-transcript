import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound, VideoUnavailable
import re
from transformers import pipeline, AutoTokenizer

st.set_page_config(page_title="YouTube Transcript Fetcher", layout="wide")
st.title("YouTube Transcript Fetcher")

url = st.text_input("Enter YouTube Video URL", key="url")

def extract_video_id(url):
    """Extracts the video ID from a YouTube URL."""
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(pattern, url)
    return match.group(1) if match else None

# Load summarizer model only once, cache in Streamlit
@st.cache_resource
def load_summarizer():
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
    return pipeline("summarization", model="facebook/bart-large-cnn", tokenizer=tokenizer)

summarizer = load_summarizer()

# Initialize transcript session state
if 'transcript' not in st.session_state:
    st.session_state.transcript = ""

# Button: Generate Transcript
if st.button("Generate Transcript"):
    if not url:
        st.error("Please enter a YouTube URL.")
        st.stop()

    video_id = extract_video_id(url)
    if not video_id:
        st.error("Invalid YouTube URL. Please enter a valid URL.")
        st.stop()

    try:
        yt_api = YouTubeTranscriptApi()
        fetched_transcript = yt_api.fetch(video_id)

        # Cleanly join all snippet texts into one paragraph
        transcript_text = " ".join(snippet.text.replace('\n', ' ').strip() for snippet in fetched_transcript)

        st.session_state.transcript = transcript_text
        st.success("Transcript fetched successfully!")
        st.write(transcript_text)

    except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable) as e:
        st.error(f"Error fetching transcript: {str(e)}")
        st.session_state.transcript = ""

# # Button: Summarize Transcript
if st.button("Summarize Transcript"):
    transcript = st.session_state.transcript
    if not transcript:
        st.error("No transcript available to summarize.")
        st.stop()

    # Truncate if too long - adjust max characters as needed
    max_char_length = 5000
    input_text = transcript[:max_char_length] if len(transcript) > max_char_length else transcript

    if not input_text.strip():
        st.error("Transcript text is empty or whitespace only, cannot summarize.")
        st.stop()

    # Optional: show input length for debugging
    st.write(f"Length of input for summarization: {len(input_text)} characters")

    summary = summarizer(input_text, max_length=130, min_length=30, do_sample=False)
    if summary and isinstance(summary, list):
        summary_text = summary[0].get('summary_text', "No summary available.")
    else:
        summary_text = "No summary available."

    st.write("Summary:\n", summary_text)
