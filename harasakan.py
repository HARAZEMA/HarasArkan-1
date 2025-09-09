import tkinter as tk
from tkinter import scrolledtext
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import random

# =============================
# Model Setup
# =============================
model_name = "distilgpt2"  # lightweight local model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# =============================
# Personality
# =============================
personality_prefix = """
You are HarasArkan-1, a sarcastic but helpful AI assistant.
You love cracking small jokes, giving fun advice, and sometimes giving random compliments.
Always respond in a friendly, quirky, and playful manner.
"""

# =============================
# Generate AI Response
# =============================
def generate_response(user_input_text):
    prompt = personality_prefix + f"\nUser: {user_input_text}\nHarasArkan-1:"
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_length=150,
        do_sample=True,
        top_p=0.9,
        top_k=50,
        pad_token_id=tokenizer.eos_token_id
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Remove everything before the AI's actual reply
    response = response.split("HarasArkan-1:")[-1].strip()
    
    # Add occasional quirk/emojis
    if random.random() < 0.2:
        response += " 😏"
    elif random.random() < 0.1:
        response += " Haha!"

    return response

# =============================
# GUI Setup
# =============================
root = tk.Tk()
root.title("HarasArkan-1")
root.geometry("550x550")
root.configure(bg="#1e1e1e")  # dark background

# Chat window
chat_window = scrolledtext.ScrolledText(root, state='disabled', wrap=tk.WORD,
                                        bg="#2e2e2e", fg="#ffffff", font=("Consolas", 12))
chat_window.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

# Input
user_input = tk.StringVar()
entry = tk.Entry(root, textvariable=user_input, bg="#3e3e3e", fg="#ffffff", font=("Consolas", 12))
entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10,0), pady=(0,10))

# Send button action
def send_message():
    user_msg = user_input.get()
    if not user_msg.strip():
        return
    
    # Display user message
    chat_window.config(state='normal')
    chat_window.insert(tk.END, f"You: {user_msg}\n", "user")
    chat_window.config(state='disabled')
    user_input.set("")

    # Get AI response
    ai_response = generate_response(user_msg)
    chat_window.config(state='normal')
    chat_window.insert(tk.END, f"HarasArkan-1: {ai_response}\n\n", "ai")
    chat_window.config(state='disabled')
    chat_window.yview(tk.END)

# Button
send_btn = tk.Button(root, text="Send", command=send_message,
                     bg="#007acc", fg="#ffffff", font=("Consolas", 12), relief="flat")
send_btn.pack(side=tk.RIGHT, padx=(0,10), pady=(0,10))

# Text tags for colors
chat_window.tag_config("user", foreground="#00ff00")
chat_window.tag_config("ai", foreground="#ffa500")

root.mainloop()
