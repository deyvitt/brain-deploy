#!/usr/bin/env python3
"""
BRAIN + Phi-2 – Web Interface (Gradio)
Deploy on Render for investor demos.
"""

import gradio as gr
import torch
import asyncio
import re
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, logging as hf_logging
from sentence_transformers import SentenceTransformer
import sys, os, pickle

hf_logging.set_verbosity_error()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# for deployment to render, we don't need : sys.path.insert(0, os.getcwd())
from brain.core.mesh import TreeRootMesh

MESH_FILE = "brain_mesh.pkl"
EMBEDDINGS_FILE = "brain_embeddings.pkl"

# ------------------------------------------------------------
# Load all components (same as phi2_memory.py)
# ------------------------------------------------------------
def load_components():
    global mesh, embedder, tokenizer, model, hidden_size, model_dtype, embeddings
    
    # Load BRAIN mesh
    if os.path.exists(MESH_FILE):
        with open(MESH_FILE, 'rb') as f:
            mesh = pickle.load(f)
        print("✅ BRAIN mesh loaded from disk.")
    else:
        mesh = TreeRootMesh()
        print("🆕 Created new BRAIN mesh.")
    mesh.max_vnis = 5000
    
    # Load embeddings
    if os.path.exists(EMBEDDINGS_FILE):
        with open(EMBEDDINGS_FILE, 'rb') as f:
            embeddings = pickle.load(f)
    else:
        embeddings = []
    
    # Load embedding model
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Load Phi-2
    print("Loading Phi-2...")
    model_name = "microsoft/phi-2"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, torch_dtype="auto")
    model.eval()
    hidden_size = model.config.hidden_size
    model_dtype = next(model.parameters()).dtype
    print("✅ Model loaded.")
    
    return mesh, embedder, tokenizer, model, hidden_size, model_dtype, embeddings

# Load once at startup
mesh, embedder, tokenizer, model, hidden_size, model_dtype, embeddings = load_components()

# ------------------------------------------------------------
# Helper functions (same as before)
# ------------------------------------------------------------
def extract_name(text):
    patterns = [
        r"(?:my name is|i am|i'm|call me|you can call me|just call me|refer to me as|it's|this is)\s+([A-Z][a-z]+)",
        r"(?:hi|hello|hey),?\s+([A-Z][a-z]+)",
        r"^([A-Z][a-z]+)(?:\s+is my name)?$",
        r"i go by\s+([A-Z][a-z]+)",
        r"everyone calls me\s+([A-Z][a-z]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text.lower())
        if match:
            return match.group(1).capitalize()
    return None

def extract_fact(text):
    text_lower = text.lower()
    if "vegetarian" in text_lower:
        return "diet", "The user is vegetarian."
    if "vegan" in text_lower:
        return "diet", "The user is vegan."
    age_match = re.search(r"(?:i am|i'm)\s+(\d+)\s+years? old", text_lower)
    if age_match:
        return "age", f"The user is {age_match.group(1)} years old."
    likes = ["pizza", "pasta", "coffee", "tea", "chocolate", "ice cream", "sushi", "burger"]
    for food in likes:
        if f"like {food}" in text_lower or f"love {food}" in text_lower:
            return "preference", f"The user likes {food}."
    color_match = re.search(r"(?:favourite|favorite) colour is (\w+)", text_lower)
    if color_match:
        return "colour", f"The user's favourite colour is {color_match.group(1)}."
    return None, None

def detect_feedback(text):
    text = text.lower().strip()
    positive = [r"\byes\b", r"\bsure\b", r"\bok\b", r"\bgood\b", r"\bhelpful\b", r"\bthanks?\b", r"\bthank you\b", r"\bworks?\b", r"\bcorrect\b", r"\bright\b", r"\bawesome\b", r"\bgreat\b", r"\blike it\b", r"\+1", r"👍"]
    negative = [r"\bno\b", r"\bnah\b", r"\bnope\b", r"\bbad\b", r"\bwrong\b", r"\bnot helpful\b", r"\bdoesn'?t help\b", r"\blousy\b", r"\bterrible\b", r"\bawful\b", r"\bincorrect\b", r"\bfail\b", r"\-1", r"👎"]
    for p in positive:
        if re.search(p, text):
            return True
    for n in negative:
        if re.search(n, text):
            return False
    return None

def text_to_embedding(text):
    return embedder.encode(text).astype('float32')

def embedding_to_tensor(emb):
    return torch.tensor(emb).reshape(1, 1, -1)

def project_to_hidden(x):
    x = x / (x.norm(dim=-1, keepdim=True) + 1e-9)
    x = x.repeat(1, 1, hidden_size // 384 + 1)
    return x[..., :hidden_size]

memory_scale = 0.15  # INCREASED from 0.05 to 0.15
memory_tensor = None

def make_memory_hook():
    def hook(module, input, output):
        if memory_tensor is not None:
            hidden = output
            mem = memory_tensor.to(dtype=hidden.dtype, device=hidden.device)
            hidden = hidden + memory_scale * mem
            return hidden
        return output
    return hook

for layer in model.model.layers:
    layer.register_forward_hook(make_memory_hook())

async def store_fact(label, text):
    global embeddings
    emb = text_to_embedding(text)
    tensor = embedding_to_tensor(emb)
    await mesh.refine(tensor, "session")
    embeddings.append((emb, label, text, 0.5))
    with open(EMBEDDINGS_FILE, 'wb') as f:
        pickle.dump(embeddings, f)

async def retrieve_fact(query):
    if not embeddings:
        return None, None
    q_emb = text_to_embedding(query)
    q_tensor = embedding_to_tensor(q_emb)
    refined = await mesh.refine(q_tensor, "session")
    refined_np = refined.detach().cpu().numpy().flatten()
    best_idx = -1
    best_sim = -1
    for i, (emb, label, text, weight) in enumerate(embeddings):
        sim = np.dot(refined_np, emb) / (np.linalg.norm(refined_np) * np.linalg.norm(emb) + 1e-9)
        sim = sim * weight
        if sim > best_sim:
            best_sim = sim
            best_idx = i
    if best_idx >= 0 and best_sim > 0.3:
        return embeddings[best_idx][2], best_idx
    return None, None

def update_fact_weight(idx, helpful):
    if idx is None:
        return
    emb, label, text, w = embeddings[idx]
    delta = 0.1 if helpful else -0.1
    new_w = max(0.0, min(1.0, w + delta))
    embeddings[idx] = (emb, label, text, new_w)
    with open(EMBEDDINGS_FILE, 'wb') as f:
        pickle.dump(embeddings, f)

async def generate(prompt):
    global memory_tensor
    tensor = embedding_to_tensor(text_to_embedding(prompt))
    refined = await mesh.refine(tensor, "session")
    memory_tensor = project_to_hidden(refined).to(dtype=model_dtype, device=model.device)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            temperature=0.7,
        )
    full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if full.startswith(prompt):
        full = full[len(prompt):].strip()
    match = re.search(r'^([^.!?\n]*[.!?\n])', full)
    if match:
        return match.group(1).strip()
    return full[:100].strip()

# ------------------------------------------------------------
# Gradio chat function
# ------------------------------------------------------------
async def respond(message, history):
    global memory_tensor
    user = message.strip()
    
    # Store name
    name = extract_name(user)
    if name:
        await store_fact("name", f"My name is {name}.")
        return f"Nice to meet you, {name}!"
    
    # Store other facts
    fact_type, fact_text = extract_fact(user)
    if fact_type:
        await store_fact(fact_type, fact_text)
        friendly = fact_text.split("The user")[-1].strip().strip('.')
        return f"I'll remember that{friendly}."
    
    # Retrieve memory
    recalled, retrieved_idx = await retrieve_fact(user)
    
    # Build prompt
    prompt = ""
    for u, a in history:
        prompt += f"User: {u}\nAssistant: {a}\n"
    if recalled:
        prompt += f"System: {recalled}\n"
    prompt += f"User: {user}\nAssistant:"
    
    response = await generate(prompt)
    if not response:
        response = "I'm not sure how to respond."
    
    # Feedback will be handled by a separate mechanism in a real app
    return response

# ------------------------------------------------------------
# Launch Gradio
# ------------------------------------------------------------
def main():
    demo = gr.ChatInterface(
        fn=respond,
        title="🧠 BRAIN + Phi-2 Memory Demo",
        description="I remember your name, diet, age, preferences, and colours across sessions!",
        theme="soft",
    )
    demo.launch(share=True)

if __name__ == "__main__":
    main()
