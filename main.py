import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import random
import os
tasks = pd.DataFrame(columns=['description', 'priority'])
try:
    tasks = pd.read_csv('tasks.csv')
    if not set(['description', 'priority']).issubset(tasks.columns):
        tasks = pd.DataFrame(columns=['description', 'priority'])
except FileNotFoundError:
    tasks = pd.DataFrame(columns=['description', 'priority'])
def save_tasks():
    tasks.to_csv('tasks.csv', index=False)
model = None
if not tasks.empty and tasks['description'].notna().any():
    vectorizer = CountVectorizer()
    clf = MultinomialNB()
    model = make_pipeline(vectorizer, clf)
    try:
        model.fit(tasks['description'].astype(str), tasks['priority'].astype(str))
    except Exception as e:
        print("Warning: failed to train model:", e)
        model = None
def add_task(description, priority):
    global tasks  
    priority = (priority or "").capitalize()
    if priority not in ['Low', 'Medium', 'High']:
        priority = 'Low'
    new_task = pd.DataFrame({'description': [description], 'priority': [priority]})
    tasks = pd.concat([tasks, new_task], ignore_index=True)
    save_tasks()
    global model
    try:
        vectorizer = CountVectorizer()
        clf = MultinomialNB()
        model = make_pipeline(vectorizer, clf)
        model.fit(tasks['description'].astype(str), tasks['priority'].astype(str))
    except Exception:
        model = None
def remove_task(description):
    global tasks
    tasks = tasks[tasks['description'] != description]
    save_tasks()
def list_tasks():
    if tasks.empty:
        print("No tasks available.")
    else:
        print(tasks)
def recommend_task():
    if tasks.empty:
        print("No tasks available for recommendations.")
        return
    if 'priority' in tasks.columns:
        high_priority_tasks = tasks[tasks['priority'].astype(str).str.lower() == 'high']
    else:
        high_priority_tasks = pd.DataFrame()
    if not high_priority_tasks.empty:
        selected = high_priority_tasks.sample(n=1).iloc[0]
        print(f"Recommended task: {selected['description']} - Priority: High")
        return
    if model is not None:
        try:
            preds = model.predict(tasks['description'].astype(str))
            df = tasks.copy()
            df['pred_priority'] = preds
            high_pred = df[df['pred_priority'].astype(str).str.lower() == 'high']
            if not high_pred.empty:
                selected = high_pred.sample(n=1).iloc[0]
                print(f"Recommended task (predicted High): {selected['description']} - Priority: {selected['pred_priority']}")
                return
        except Exception:
            pass
    selected = tasks.sample(n=1).iloc[0]
    print(f"No High-priority tasks found. Random recommendation: {selected['description']} - Priority: {selected['priority']}")
while True:
    print("\nTask Management App")
    print("1. Add Task")
    print("2. Remove Task")
    print("3. List Tasks")
    print("4. Recommend Task")
    print("5. Exit")
    choice = input("Select an option: ").strip()
    if choice == "1":
        description = input("Enter task description: ").strip()
        priority = input("Enter task priority (Low/Medium/High): ").strip().capitalize()
        add_task(description, priority)
        print("Task added successfully.")
    elif choice == "2":
        description = input("Enter task description to remove: ").strip()
        remove_task(description)
        print("Task removed successfully.")
    elif choice == "3":
        list_tasks()
    elif choice == "4":
        recommend_task()
    elif choice == "5":
        print("Goodbye!")
        break
    else:
        print("Invalid option. Please select a valid option.")