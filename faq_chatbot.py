import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- FAQ Knowledge Base ---
# You can add, edit, or remove questions and answers here to fit any product or topic!
FAQ_DATA = [
    {
        "question": "What is CodeAlpha?",
        "answer": "CodeAlpha is a leading software development company dedicated to driving innovation across emerging technologies and offering hands-on internship programs."
    },
    {
        "question": "How do I submit my completed internship tasks?",
        "answer": "You must upload your source code to GitHub in a repository named 'CodeAlpha_ProjectName', record a video explanation for LinkedIn, and submit the links via the official Submission Form."
    },
    {
        "question": "Will I get a certificate after completing the internship?",
        "answer": "Yes! Upon successful completion, you will receive a QR-verified Completion Certificate, a Unique ID Certificate, and potentially a Letter of Recommendation based on your performance."
    },
    {
        "question": "How many tasks do I need to complete?",
        "answer": "According to instructions, you need to complete any 2 or 3 tasks out of the 4 listed in your respective domain task list."
    },
    {
        "question": "What should I name my GitHub repository?",
        "answer": "Your repository must be named exactly according to the format: CodeAlpha_ProjectName (for example: CodeAlpha_ChatbotForFAQs)."
    },
    {
        "question": "Who can I contact if I face issues with my tasks?",
        "answer": "You can reach out to the CodeAlpha mentorship team or check community forums/support channels provided in your internship onboarding materials."
    }
]

# --- NLP Preprocessing & Matching Logic ---

def preprocess_text(text):
    """Cleans and tokenizes raw input text for better similarity matching."""
    text = text.lower().strip()
    # Remove special punctuation but keep basic alphanumeric spacing
    text = re.sub(r"[^\w\s]", "", text)
    return text

def get_bot_response(user_query):
    """Processes the query and calculates Cosine Similarity against the FAQ list."""
    cleaned_query = preprocess_text(user_query)
    
    if not cleaned_query:
        return "I didn't quite catch that. Could you please type a valid question?"

    # Extract all questions from our knowledge base and preprocess them
    faq_questions = [preprocess_text(faq["question"]) for faq in FAQ_DATA]
    
    # Append the user's query to the end of the list temporary for vector calculation
    corpus = faq_questions + [cleaned_query]
    
    # Convert text data into TF-IDF numerical vectors
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    # Compute Cosine Similarity between user query (last item) and all FAQ questions
    # Matrix slicing: tfidf_matrix[-1] is the user query, tfidf_matrix[:-1] are the FAQ questions
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])[0]
    
    # Find the index of the highest similarity score
    best_match_idx = similarity_scores.argmax()
    highest_score = similarity_scores[best_match_idx]
    
    # Set a confidence threshold (e.g., 0.25). If the match score is below this, the bot doesn't assume it knows the answer.
    if highest_score > 0.25:
        return FAQ_DATA[best_match_idx]["answer"]
    else:
        return "I'm sorry, I couldn't find an exact match for that question in my FAQs. Try rephrasing your question or checking your spelling!"


# --- Chat UI Implementation ---

def send_message(event=None):
    """Handles updating the UI log when messages are sent."""
    user_text = user_input.get().strip()
    if not user_text:
        return

    # Display user message in chat log
    chat_log.config(state=tk.NORMAL)
    chat_log.insert(tk.END, f"You: {user_text}\n", "user_style")
    user_input.delete(0, tk.END) # Clear text entry field
    
    # Fetch and display bot response
    bot_text = get_bot_response(user_text)
    chat_log.insert(tk.END, f"Bot: {bot_text}\n\n", "bot_style")
    
    chat_log.config(state=tk.DISABLED)
    chat_log.yview(tk.END) # Auto-scroll to the bottom

# Layout Setup
root = tk.Tk()
root.title("CodeAlpha - FAQ Chatbot Assistant")
root.geometry("500x600")
root.configure(bg="#f1f5f9")

# Header Banner
header = tk.Label(root, text="🤖 CodeAlpha Support Bot", font=("Helvetica", 14, "bold"), bg="#0f172a", fg="white", pady=12)
header.pack(fill=tk.X)

# Scrolled Text Box for Chat History Log
chat_log = scrolledtext.ScrolledText(root, wrap=tk.WORD, state=tk.DISABLED, font=("Helvetica", 11), bg="white", bd=1, relief=tk.SOLID)
chat_log.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

# Text Tag Configurations for styling user vs bot bubbles
chat_log.tag_config("user_style", foreground="#2563eb", font=("Helvetica", 11, "bold"))
chat_log.tag_config("bot_style", foreground="#334155", font=("Helvetica", 11))

# Initial Greeting
chat_log.config(state=tk.NORMAL)
chat_log.insert(tk.END, "Bot: Hello! I am your CodeAlpha Internship assistant. Ask me anything about your tasks, certificates, or submissions!\n\n", "bot_style")
chat_log.config(state=tk.DISABLED)

# Input Field Row Frame
input_frame = tk.Frame(root, bg="#f1f5f9")
input_frame.pack(fill=tk.X, padx=15, pady=(0, 15))

user_input = ttk.Entry(input_frame, font=("Helvetica", 12))
user_input.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6)
user_input.bind("<Return>", send_message) # Pressing 'Enter' triggers send_message

send_button = tk.Button(input_frame, text="Send", font=("Helvetica", 11, "bold"), bg="#10b981", fg="white", activebackground="#059669", activeforeground="white", cursor="hand2", padx=20, command=send_message)
send_button.pack(side=tk.RIGHT, padx=(10, 0))

# Start Application Loop
root.mainloop()