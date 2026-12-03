import time
from pinecone import Pinecone
from pinecone_plugins.assistant.models.chat import Message

pc = Pinecone(api_key="pcsk_sJEGU_PxHnVr4QLKGrjATFWoTruy5en71GJS34Eib41pVkaSTSuaHd1DdFX29MtcYFh5N")

# --- Step 1: Create or get the assistant ---
try:
    assistant = pc.assistant.create_assistant(
        assistant_name="example-assistant",
        instructions="Answer in polite, short sentences. Use American English spelling and vocabulary.",
        timeout=30
    )
    print("✅ Assistant created successfully!")
except Exception as e:
    if "ALREADY_EXISTS" in str(e):
        print("ℹ️  Assistant already exists, retrieving it...")
        assistant = pc.assistant.Assistant(assistant_name="example-assistant")
    else:
        raise e

# --- Step 2: Upload a document ---
print("\n📄 Uploading document...")
try:
    response = assistant.upload_file(file_path="./sample.txt", timeout=60)
    print(f"✅ File uploaded: {response.name}")
    # Wait for the file to be processed
    print("⏳ Waiting for file to be processed...")
    time.sleep(10)
except Exception as e:
    print(f"⚠️  Upload issue: {e}")

# --- Step 3: Chat with the assistant ---
print("\n💬 Asking the assistant a question...")
msg = Message(role="user", content="What is Pinecone used for?")
response = assistant.chat_completions(messages=[msg])

print(f"\n🤖 Answer: {response.choices[0].message.content}")