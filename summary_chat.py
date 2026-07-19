from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ==========================================
# 1. Gemini API Key
# ==========================================

api_key = "YOUR_GEMINI_API_KEY"


# ==========================================
# 2. Initialize Gemini Model
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7,
    google_api_key=api_key
)


# ==========================================
# 3. Create Output Parser
# ==========================================

parser = StrOutputParser()


# ==========================================
# 4. Main Chat Prompt
# ==========================================

chat_template = """
You are a helpful AI assistant.

Here is a summary of the older conversation:
{summary}

Here are the recent messages:
{recent_messages}

Current user question:
{question}

Use the conversation summary and recent messages
to understand the context of the user's current question.

Give a short and clear answer.
"""

chat_prompt = PromptTemplate.from_template(chat_template)


# ==========================================
# 5. Create Chat Chain
# ==========================================

chat_chain = chat_prompt | llm | parser


# ==========================================
# 6. Summary Prompt
# ==========================================

summary_template = """
Summarize the following conversation.

Keep only important information that may be useful
for answering future questions.

Conversation:
{old_messages}

Previous Summary:
{previous_summary}

Create a short summary.
Do not include unnecessary details.
"""

summary_prompt = PromptTemplate.from_template(summary_template)


# ==========================================
# 7. Create Summary Chain
# ==========================================

summary_chain = summary_prompt | llm | parser


# ==========================================
# 8. Conversation History
# ==========================================

history = []


# ==========================================
# 9. Conversation Summary
# ==========================================

summary = ""


# ==========================================
# 10. Recent Messages Limit
# ==========================================

MAX_MESSAGES = 6


# ==========================================
# 11. Start Chat
# ==========================================

while True:

    question = input("\nYou: ")

    # Exit Chat
    if question.lower() == "exit":
        print("Chat ended.")
        break


    # ======================================
    # Get Recent Messages
    # ======================================

    recent_messages = history[-MAX_MESSAGES:]


    # Convert Recent Messages to String
    recent_messages_text = "\n".join(recent_messages)


    # ======================================
    # Get Old Messages
    # ======================================

    old_messages = history[:-MAX_MESSAGES]


    # Convert Old Messages to String
    old_messages_text = "\n".join(old_messages)


    # ======================================
    # Update Summary if Old Messages Exist
    # ======================================

    if old_messages:

        summary = summary_chain.invoke({
            "old_messages": old_messages_text,
            "previous_summary": summary
        })


    # ======================================
    # Generate Final AI Response
    # ======================================

    response = chat_chain.invoke({
        "summary": summary,
        "recent_messages": recent_messages_text,
        "question": question
    })


    # ======================================
    # Print AI Response
    # ======================================

    print("\nAI:", response)


    # ======================================
    # Save Conversation
    # ======================================

    history.append(f"User: {question}")
    history.append(f"AI: {response}")