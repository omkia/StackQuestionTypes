# This Python code implements the methodology described in the paper:
# "Analyzing Stack Overflow Question Types and Answer Characteristics: Implications for Designing and Benchmarking Coding Assistant LLMs"
# by Omid Mohammadi Kia and Mahmood Neshati.
#
# Assumptions:
# - Stack Overflow data dump (Posts.xml) is downloaded from https://archive.org/download/stackexchange and placed in the working directory.
# - Requires libraries: pandas, xml.etree.ElementTree, transformers, datasets, nltk, spacy, beautifulsoup4, lizard, scipy, statsmodels.
# - For fine-tuning RoBERTa, a GPU is recommended.
# - Manual annotation is simulated here; in practice, use human annotators for the subset.

import xml.etree.ElementTree as ET
import pandas as pd
from datetime import datetime
import random  # For simulation
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import torch
import nltk
from bs4 import BeautifulSoup
import re
import spacy
import lizard
from scipy.stats import chi2_contingency, f_oneway
import statsmodels.api as sm
from statsmodels.formula.api import logit
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

nltk.download('punkt')

# Step 1: Data Collection
import hashlib  # Add at top

def parse_so_dump(xml_file='Posts.xml', start_year=2020, end_year=2024, min_upvotes=5, languages=['python', 'java', 'javascript', 'c++']):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    posts = {}  # Store all posts by ID
    for post in root.findall('row'):
        post_id = post.get('Id')
        posts[post_id] = post  # Store full post Element
    
    questions = []
    for post_id, post in posts.items():
        post_type = post.get('PostTypeId')
        if post_type != '1':  # Only questions
            continue
        # ... (keep existing filters for date, score, tags)
        accepted_answer_id = post.get('AcceptedAnswerId')
        if not accepted_answer_id or accepted_answer_id not in posts:
            continue  # Ensure answer exists
        # Duplicate check: Skip if body contains duplicate link (approximation; use PostLinks.xml for real)
        if 'possible duplicate' in post.get('Body', '').lower():
            continue
        # Anonymize user ID
        owner_id = post.get('OwnerUserId')
        if owner_id:
            post.set('OwnerUserId', hashlib.sha256(owner_id.encode()).hexdigest())
        questions.append({
            'Id': post_id,
            'Title': post.get('Title'),
            'Body': post.get('Body'),
            'Tags': tags,
            'AcceptedAnswerId': accepted_answer_id,
            'Score': score,
            'AnswerBody': posts[accepted_answer_id].get('Body')  # Add answer body
        })
    
    df = pd.DataFrame(questions)
    df = df.sample(n=min(50000, len(df)), random_state=42)
    return df

# Step 2: Question Classification
# Define categories
categories = ['conceptual', 'debugging', 'best_practice']

def prepare_data_for_training(df_subset):
    # Load real annotations (download from Github or annotate manually)
    annotations = pd.read_csv('annotated_subset.csv')  # Assume file with 'Id' and 'label'
    df_subset = df_subset.merge(annotations, on='Id')
    inputs = [f"[CLS] {row['Title']} {row['Body']} [SEP] {' [SEP] '.join(row['Tags'])}" for _, row in df_subset.iterrows()]
    dataset = Dataset.from_dict({'text': inputs, 'labels': df_subset['label']})
    return dataset

def fine_tune_roberta(dataset):
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    
    def tokenize_function(examples):
        return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=512)
    
    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    train_test = tokenized_dataset.train_test_split(test_size=0.2)
    train_dataset = train_test['train']
    eval_dataset = train_test['test']
    
    model = RobertaForSequenceClassification.from_pretrained('roberta-base', num_labels=3)
    
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        greater_is_better=True,
        learning_rate=2e-5,
    )
    
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = torch.argmax(torch.from_numpy(logits), dim=-1)
        return {
            'f1': f1_score(labels, predictions, average='macro'),
            'precision': precision_score(labels, predictions, average='macro'),
            'recall': recall_score(labels, predictions, average='macro')
        }
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics
    )
    
    trainer.train()
    model.save_pretrained('./fine_tuned_roberta')
    tokenizer.save_pretrained('./fine_tuned_roberta')
    return model, tokenizer

def classify_questions(df, model, tokenizer, confidence_threshold=0.7):
    inputs = [f"[CLS] {row['Title']} {row['Body']} [SEP] {' [SEP] '.join(row['Tags'])}" for _, row in df.iterrows()]
    tokenized = tokenizer(inputs, padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        outputs = model(**tokenized)
    probs = torch.softmax(outputs.logits, dim=1)
    max_probs, preds = torch.max(probs, dim=1)
    df['type'] = [categories[p] if mp >= confidence_threshold else 'manual_review' for p, mp in zip(preds, max_probs)]
    # Manual review for low confidence (simulate)
    manual_idx = df[df['type'] == 'manual_review'].index
    df.loc[manual_idx, 'type'] = [random.choice(categories) for _ in manual_idx]
    return df

# Step 3: Answer Analysis
nlp = spacy.load('en_core_web_sm')

def extract_answer_attributes(answer_body):
    soup = BeautifulSoup(answer_body, 'html.parser')
    text = soup.get_text()
    
    # Length
    words = nltk.word_tokenize(text)
    length = len(words)
    length_cat = 'short' if length < 150 else 'medium' if length <= 400 else 'long'
    
    # Code presence
    code_blocks = soup.find_all('code')
    code_present = len(code_blocks) > 0
    code_lines = sum(len(cb.text.split('\n')) for cb in code_blocks) if code_present else 0
    complexity = 0
    if code_present:
        code_text = '\n'.join(cb.text for cb in code_blocks)
        analysis = lizard.analyze_file.analyze_source_code('temp.py', code_text)
        complexity = analysis.average_cyclomatic_complexity if analysis.function_list else 0
    
    # Image inclusion
    images = soup.find_all('img')
    image_present = len(images) > 0
    
    # References
    links = re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text)
    # Exclude internal SO links (simplify: count all external)
    ref_count = len([link for link in links if 'stackoverflow.com' not in link])
    
    return {
        'length': length,
        'length_cat': length_cat,
        'code_present': code_present,
        'code_lines': code_lines,
        'code_complexity': complexity,
        'image_present': image_present,
        'ref_count': ref_count
    }

# In practice, fetch answers using SO API or from dump; simulate here
def analyze_answers(df):
    attributes = []
    for _, row in df.iterrows():
        attrs = extract_answer_attributes(row['AnswerBody'])  # Use real body
        attrs['type'] = row['type']
        attrs['accepted'] = 1  # All have accepted, but for alternatives, compute rate
        attributes.append(attrs)
    attr_df = pd.DataFrame(attributes)
    return attr_df

# Step 4: Statistical Analysis
def perform_stats(attr_df):
    # Chi-square for categorical
    for attr in ['code_present', 'image_present']:
        if attr + '_cat' in attr_df.columns:  # For length_cat
            attr = attr + '_cat'
        contingency = pd.crosstab(attr_df['type'], attr_df[attr])
        chi2, p, _, _ = chi2_contingency(contingency)
        print(f"Chi-square for {attr}: chi2={chi2}, p={p}")
      
    
    # ANOVA for continuous
    groups = [attr_df[attr_df['type'] == cat]['length'] for cat in categories]
    f_stat, p = f_oneway(*groups)
    print(f"ANOVA for length: F={f_stat}, p={p}")
    
    # Tukey HSD
    tukey = pairwise_tukeyhsd(attr_df['length'], attr_df['type'])
    print(tukey)
    
    # Logistic regression for acceptance
    attr_df['debugging'] = (attr_df['type'] == 'debugging').astype(int)
    attr_df['code_present_int'] = attr_df['code_present'].astype(int)
    attr_df['interaction'] = attr_df['debugging'] * attr_df['code_present_int']
    model = logit('accepted ~ debugging + code_present_int + interaction', data=attr_df).fit()

  
    print(model.summary())

# Main execution
if __name__ == "__main__":
    # Parse data (assuming Posts.xml is available)
    df_questions = parse_so_dump()
    # Simulate subset for annotation -> Change to:
    subset = df_questions.groupby('Tags').sample(frac=0.1)  # Stratified by tags, approx 5,000
    dataset = prepare_data_for_training(subset)
    
    # Fine-tune model
    model, tokenizer = fine_tune_roberta(dataset)
    
    # Classify all
    df_classified = classify_questions(df_questions, model, tokenizer)
    
    # Analyze answers
    df_attributes = analyze_answers(df_classified)
    
    # Stats
    perform_stats(df_attributes)
    
    # Save annotated dataset (pseudonymized)
    df_classified.drop(columns=['Id'], inplace=True)
    df_classified.to_csv('annotated_so_questions.csv', index=False)
    print("Analysis complete. Annotated dataset saved.")
