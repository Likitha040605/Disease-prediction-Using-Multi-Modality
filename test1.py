
import google.genai as genai

# 1. Initialize the Client (Best practice for the new SDK)
# Pass the API key explicitly to the Client constructor.
client = genai.Client(api_key="AIzaSyCYCO1MSDG4Erifd2dg4go1HgikrcGUW6c")

# 2. Create the Chat Session
# This establishes the conversational context.
chat_session = client.chats.create(
    model="gemini-2.5-flash" # Use a current model
)

# 3. Send the first message (This is the API call)
# The system instruction is handled by the model's setup, or you can use
# a system_instruction parameter when creating the chat_session.
user_message = "Explain Alzheimer's disease in simple terms."
response = chat_session.send_message(user_message)

# 4. Print the generated text using the .text property
# The response object uses the standard .text property
print(response.text)