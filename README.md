# SeniorCare Ally – Multilingual AI Care Assistant

## Overview

SeniorCare Ally is a multilingual AI chatbot designed to assist older adults and caregivers with everyday questions related to well-being, routines, and emotional support.

The chatbot uses the **Qwen Instruct language model** through the **Ollama local inference framework** to generate responses.  
It supports multiple languages and includes **text-to-speech output**, allowing users to hear responses spoken aloud.

The system is designed with safety considerations and encourages contacting healthcare professionals for serious medical concerns.

---

## Features

- Multilingual conversational AI
- Local LLM inference using **Qwen Instruct models**
- Integration with **Ollama API**
- Text-to-Speech responses using **gTTS**
- Context-aware conversation memory
- Safety-oriented responses for healthcare topics
- Simple command-line interface

---

## Supported Languages

The chatbot supports the following languages:

- English
- Hindi
- Marathi
- Tamil
- Telugu
- Bengali
- Gujarati
- Kannada
- Malayalam
- Punjabi
- French
- German
- Russian

The user selects the language at the start of the program.

---
User Input
↓
CLI Interface
↓
Conversation History
↓
Prompt Construction
↓
Ollama API
↓
Qwen Instruct Model
↓
Generated Response
↓
Text-to-Speech Output


---

## Project Structure
seniorcare-ally-chatbot/
│
├── README.md
├── requirements.txt
│
└── src/
└── chatbot.py
## Requirements

Required Python libraries:


gtts
playsound
requests


Install dependencies:


pip install -r requirements.txt


---

## Installing Ollama

Download Ollama from:

https://ollama.ai

After installation, pull the Qwen model:


ollama run qwen3:4b-instruct


Make sure Ollama is running locally before starting the chatbot.

The chatbot communicates with Ollama using the local API endpoint:


http://localhost:11434/api/generate


---

## Running the Chatbot

Run the chatbot from the project directory:


python src/chatbot.py


You will be prompted to choose a language and then begin chatting.

Example interaction:


You: I feel tired all the time. What can help?

SeniorCare Ally: Feeling tired can have many causes. It may help to maintain regular sleep, light daily exercise, and balanced meals. If the tiredness continues for many days, it would be wise to speak with a healthcare professional.


Type `exit` to end the session.

---

## Safety Design

The chatbot includes system instructions guiding the model to:

- avoid medical diagnosis
- encourage professional medical consultation for serious symptoms
- respond in simple and supportive language
- promote safe routines and well-being

These safeguards help reduce the risk of misleading advice.

---

## Technologies Used

- Python
- Ollama
- Qwen Instruct Language Models
- gTTS (Google Text-to-Speech)
- Requests library for API communication

---

## Future Improvements

Possible future extensions include:

- Web-based user interface
- Voice input using speech recognition
- Persistent conversation memory
- Health reminder integrations
- Retrieval-augmented generation for medical information

---

## Author

AI / Machine Learning student working on deep learning systems, LLM applications, and applied AI tools.
## System Architecture

