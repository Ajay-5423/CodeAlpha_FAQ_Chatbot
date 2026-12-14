
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #eef5ff, #f8fbff);
}

.main .block-container {
    max-width: 850px;
    padding-top: 2rem;
}

h1 {
    color: #2563eb;
    text-align: center;
    font-weight: bold;
}

.stButton button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}

.stChatMessage {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# FAQ Database
faq_questions = [
    "What is your name?",
    "What is Python?",
    "What is Java?",
    "What is Artificial Intelligence?",
    "What is Machine Learning?",
    "What is Streamlit?",
    "What is your purpose?",
    "How can I contact support?",
    "What are your working hours?"
]

faq_answers = [
    "I am a FAQ Chatbot.",
    "Python is a popular programming language.",
    "Java is an object-oriented programming language.",
    "Artificial Intelligence is the ability of machines to perform intelligent tasks.",
    "Machine Learning is a branch of AI that allows computers to learn from data.",
    "Streamlit is a Python library used to create web applications.",
    "My purpose is to answer frequently asked questions.",
    "You can contact support through our support email.",
    "Our working hours are 9 AM to 5 PM."
]

# TF-IDF Model
vectorizer = TfidfVectorizer(stop_words="english")
question_vectors = vectorizer.fit_transform(faq_questions)

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Header
st.title("🤖 FAQ Chatbot")
st.write("Welcome! Ask me anything about our FAQs.")

st.markdown("### 💡 Suggested Questions")

st.markdown("""
- What is Python?
- What is Java?
- What is Artificial Intelligence?
- What is Machine Learning?
- What is Streamlit?
""")

# Clear Chat Button
if st.button("🗑️ Clear Chat"):
    st.session_state.messages = []
    st.rerun()

# Display Previous Messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User Input
user_question = st.chat_input("Type your question here...")

if user_question:

    # Show User Message
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    # Find Best Matching FAQ
    user_vector = vectorizer.transform([user_question])

    similarity = cosine_similarity(
        user_vector,
        question_vectors
    )

    best_match = similarity.argmax()
    confidence = similarity[0][best_match]

    # Generate Answer
    if confidence > 0.25:
        answer = faq_answers[best_match]
    else:
        answer = "Sorry, I don't know the answer. Please ask another question."

    # Save Bot Response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    st.rerun()

# Footer
st.divider()
st.caption("Built with Python, Streamlit and Scikit-learn | CodeAlpha AI Internship")
