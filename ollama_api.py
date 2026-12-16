import os
import requests
import json
import argparse
from ollama import Client
import time

INITIAL_PROMPT = (
                  "You are a personalized healthcare agent "
                  "trained to predict stress score which ranges from 1 to "
                  "5 based on physiological data and user information."
                  )

OBJECTIVE_DATA = ["steps", "calories", "resting_heart_rate", "sleep_minutes"]
SUBJECTIVE_DATA = ["fatigue", "mood", "sleep_quality"]
EVALUATION_PATH = './evaluation'
INTERVAL_MAP = {
        "1d": "1_day",
        "1w": "1_week",
        "2w": "2_weeks",
        "1m": "1_month"
    }

SENTENCE_FOR_TASKS = {
    "steps": "Steps",
    "calories": "Burned Calories in kcal",
    "resting_heart_rate": "Resting heart rate in bpm",
    "sleep_minutes": "Sleep in Hours",
    "fatigue": "Fatigue (Out of 5)",
    "mood": "Mood (Out of 5)",
    "sleep_quality": "Sleep Quality (Out of 5)"
}

start_time = time.time()
client = Client()

# if __name__ == "__main__":
#     number_of_questions = 3
#     question_number = 0

#     while question_number < number_of_questions:
#         question = str(input('Question: '))
#         data = {
#             'model': 'qwen3:8b',
#             'messages': [{'role': 'user', 'content': question}],
#             'stream': False
#         }
#         url = 'http://localhost:11434/api/chat'
#         response = requests.post(url, json=data)

#         response_json = json.loads(response.text)
#         filename = f"response_{question_number}.json"
#         with open(filename, "w") as f:
#             json.dump(response_json, f, indent=4)

#         ai_reply = response_json['message']['content']
#         print(f'AI: {ai_reply}')
#         question_number += 1

def create_task_dir(args):
  
    model_dir = os.path.join(EVALUATION_PATH, args.model)
    os.makedirs(model_dir, exist_ok=True)
    if args.add_subjective and args.add_objective:
        sub_obj_dir = os.path.join(model_dir, 'subjective_objective')
        os.makedirs(sub_obj_dir, exist_ok=True)
        return sub_obj_dir
    elif args.add_subjective:
        sub_dir = os.path.join(model_dir, 'subjective')
        os.makedirs(sub_dir, exist_ok=True)
        return sub_dir
    elif args.add_objective:
        obj_dir = os.path.join(model_dir, 'objective')
        os.makedirs(obj_dir, exist_ok=True)
        return obj_dir
    else:
        print("Please add at least one of --add_subjective or --add_objective flags.")
        exit(1)
        return None

def create_interval_dir(args, base_path):

    interval_dir = os.path.join(base_path, INTERVAL_MAP[args.interval])
    os.makedirs(interval_dir, exist_ok=True)
    return interval_dir

def main(args, settings, initial_prompt, participant_task_data, participant_info, file_path):
    first_part_of_prompt = (f"Given the user's profile as: {participant_info['age']}-year-old, "
                             f"sex: {participant_info['gender']} and height: {participant_info['height']} cm, "
                             f"The recorded data from today is:")
    print("Starting main function...")
    tasks_to_include = []
    if args.add_objective and args.add_subjective:
        tasks_to_include = OBJECTIVE_DATA + SUBJECTIVE_DATA
    elif args.add_objective:
        tasks_to_include = OBJECTIVE_DATA
    elif args.add_subjective:
        tasks_to_include = SUBJECTIVE_DATA
    
    response_data = []
    for day_data in participant_task_data.keys():
        start_time_elapsed = time.time() - start_time
        print(f"Processing data for day: {day_data}. Time elapsed so far: {start_time_elapsed:.2f} seconds")
        prompt = first_part_of_prompt
        for task in tasks_to_include:
            if task in participant_task_data[day_data]:
                if task == "sleep_minutes":
                    entry  = participant_task_data[day_data][task]
                    value = int(entry) if entry != None else None  # Convert minutes to hours
                else:
                    value = participant_task_data[day_data][task]
                sentence = SENTENCE_FOR_TASKS[task]
                prompt += f"\n{sentence}: {value}"
        prompt += "\nWhat is the predicted stress level?"
        prompt += "\nScore 3 is normal, and 1-2 are scores below normal, and 4-5 are scores above normal."
        prompt += "\nThe response should be a single discrete integer value. Use the following format to produce output:\n\"The predicted stress level is [Your response here]\""
        

        iteration_list = []
        for _ in range(3):  # Retry mechanism
            resp = client.chat(
                model=args.model,                      # e.g., "qwen:4b"
                messages=[{'role': 'user', 'content': prompt}],
                options={
                    'temperature': args.temperature,
                    'seed': args.seed,
                    },
                think=False,                      
                stream=False                           # same behavior as your HTTP call
            )
            
            response_json = resp
            
            response_entry = {
                "response": {
                    "predicted_day": day_data,
                    "created_at": response_json['created_at'],
                    "prompt": prompt,
                    "response": response_json['message']['content'],
                    "stress_ground_truth": participant_task_data[day_data]['stress_level'],
                    "generationCompletionInformation": {
                        "total_duration": response_json['total_duration'],
                        'load_duration': response_json['load_duration'],
                        'prompt_eval_count': response_json['prompt_eval_count'],
                        'prompt_eval_duration': response_json['prompt_eval_duration'],
                        'eval_count': response_json['eval_count'],
                        'eval_duration': response_json['eval_duration'],
                        'tokens_per_second': response_json['eval_count'] / (response_json['eval_duration'] * 10**9) if response_json['done'] else None
                    }
                }
            }
            iteration_list.append(response_entry)
        response_data.append(iteration_list)
        print(f"Time taken for response {day_data}: {time.time() - start_time_elapsed:.2f} seconds")
        
    merged_data = settings | initial_prompt | {"responses": response_data}

    with open(file_path, 'w') as f:
        json.dump(merged_data, f, indent=2)
    start_time_elapsed = time.time() - start_time
    print(f"Total time elapsed for all predictions: {start_time_elapsed:.2f} seconds")
    exit(0)




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demo program")
    parser.add_argument('--participant_number', type=int, required=True, help='Participant number (e.g., 1 for p01)')
    parser.add_argument('--model', type=str, required=True, help='Model to use')
    parser.add_argument('--add_subjective',action='store_true', help='Add subjective data to the prompt')
    parser.add_argument('--add_objective',action='store_true', help='Add objective data to the prompt')
    parser.add_argument("--interval", type=str, choices=["1d", "1w", "2w", "1m"], default="1d",
        help="Evaluation interval: 1d=1 day, 1w=1 week, 2w=2 weeks, 1m=1 month"
    )
    parser.add_argument('--temperature', type=float, default=0.7, help='Temperature for response randomness')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    args = parser.parse_args()

    # data = {
    #     'model': args.model,
    #     'messages': [{'role': 'system', 'content': INITIAL_PROMPT}],
    #     'stream': False,
    #     'think' : False,
    #     'options': {
    #         'temperature': args.temperature,
    #         'seed': args.seed
    #     }
    # }
    
    # url = 'http://localhost:11434/api/chat'
    # response = requests.post(url, json=data)
    # response_json = json.loads(response.text)
    resp = client.chat(
        model=args.model,                      # e.g., "qwen:4b"
        messages=[{'role': 'system', 'content': INITIAL_PROMPT}],
        options={
            'temperature': args.temperature,
            'seed': args.seed,
            'think': False
            },
        think=False,                      
        stream=False                           # same behavior as your HTTP call
        )
    response_json = resp
   


    task_path_to_write = create_task_dir(args)
    interval_path_to_write = create_interval_dir(args, task_path_to_write)
    file_path = os.path.join(interval_path_to_write, f'p{args.participant_number:02d}_T{args.temperature}.json')


    settings = {"settings": {
        "model": args.model,
        "add_subjective": args.add_subjective,
        "add_objective": args.add_objective,
        "temperature": args.temperature,
        "seed": args.seed,
        "interval": args.interval,
        "participant_id": f"p{args.participant_number:02d}"
    }}

    initial_prompt = {
        "initial_prompt" : {
        "created_at": response_json['created_at'],
        "prompt": INITIAL_PROMPT,
        "response": response_json['message']['content'],
        "generationCompletionInformation": {
            "total_duration": response_json['total_duration'],
            'total_duration': response_json['total_duration'],
            'load_duration': response_json['load_duration'],
            'prompt_eval_count': response_json['prompt_eval_count'],
            'prompt_eval_duration': response_json['prompt_eval_duration'],
            'eval_count': response_json['eval_count'],
            'eval_duration': response_json['eval_duration'],
            'tokens_per_second': response_json['eval_count'] / (response_json['eval_duration'] * 10**9) if response_json['done'] else None
            }
        }
    }

    participant_id = f'p{args.participant_number:02d}'
    participant_data_file = os.path.join(f'./p{args.participant_number:02d}_daily_summary.json')
    with open(participant_data_file, 'r') as f:
        participant_task_data = json.load(f)

    participant_info_file = os.path.join('./participants.json')
    with open(participant_info_file, 'r') as f:
        participants = json.load(f)
    participant_info = participants[participant_id]


    main(args, settings,initial_prompt, participant_task_data, participant_info, file_path)

# Example usage:# python ollama_api.py --participant_number 1 --model qwen3:8b --add_subjective --add_objective --temperature 0.7 --seed 42 --interval 1d
