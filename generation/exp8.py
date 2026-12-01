import sys
import subprocess
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers', 'accelerate', 'bitsandbytes', 'langchain-core', 'langchain-huggingface', 'huggingface_hub'])

import torch
from getpass import getpass
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate

if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU in Colab')
login(token=getpass('Hugging Face token: '))
name = 'meta-llama/Llama-2-7b-chat-hf'
config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, quantization_config=config, device_map='auto')
generator = pipeline('text-generation', model=model, tokenizer=tokenizer, max_new_tokens=150, do_sample=True, temperature=0.7, return_full_text=False, pad_token_id=tokenizer.eos_token_id)
llm = HuggingFacePipeline(pipeline=generator)
prompt = PromptTemplate.from_template('<s>[INST] You are a helpful educational assistant. Answer in simple language: {question} [/INST]')
chain = prompt | llm
print(chain.invoke({'question': 'What is Generative AI? Explain with an example.'}))
while True:
    question = input('You: ')
    if question.strip().lower() == 'exit':
        print('Goodbye!')
        break
    print('Chatbot:', chain.invoke({'question': question}))
