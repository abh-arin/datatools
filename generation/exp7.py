import sys
import subprocess
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers', 'datasets', 'peft', 'accelerate'])

import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, TrainingArguments, Trainer
from peft import LoraConfig, TaskType, get_peft_model

texts = [
    'The teaching was excellent and very helpful',
    'I really enjoyed this lecture',
    'The explanation was clear and simple',
    'This was a wonderful learning experience',
    'The lecture was confusing and boring',
    'I did not understand the explanation',
    'The session was disappointing',
    'The teaching was not helpful'
]
labels = [1, 1, 1, 1, 0, 0, 0, 0]
dataset = Dataset.from_dict({'text': texts, 'label': labels})
name = 'distilbert/distilbert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(name)
dataset = dataset.map(lambda batch: tokenizer(batch['text'], truncation=True), batched=True, remove_columns=['text'])
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
config = LoraConfig(task_type=TaskType.SEQ_CLS, r=4, lora_alpha=8, lora_dropout=0.1, target_modules=['q_lin', 'v_lin'], modules_to_save=['pre_classifier', 'classifier'])
model = get_peft_model(model, config)
model.print_trainable_parameters()
args = TrainingArguments(output_dir='./results', per_device_train_batch_size=16, num_train_epochs=5, learning_rate=2e-4, logging_steps=1, save_strategy='no', report_to='none', seed=42)
trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=DataCollatorWithPadding(tokenizer))
trainer.train()
model.eval()
tests = ['The teacher explained everything clearly', 'The lecture was disappointing']
inputs = tokenizer(tests, padding=True, truncation=True, return_tensors='pt').to(next(model.parameters()).device)
with torch.no_grad():
    predictions = model(**inputs).logits.argmax(dim=1).tolist()
for text, prediction in zip(tests, predictions):
    print(text, 'Positive' if prediction == 1 else 'Negative')
