import os
import json
import argparse
import time
from ollama import Client, ResponseError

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


def create_task_dir(args, model):

    model_dir = os.path.join(EVALUATION_PATH, model)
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


def create_interval_dir(args, base_path):

    interval_dir = os.path.join(base_path, INTERVAL_MAP[args.interval])
    os.makedirs(interval_dir, exist_ok=True)
    return interval_dir


def generation_info(response_json):
    # Ollama reports all durations in nanoseconds
    eval_duration = response_json['eval_duration']
    return {
        "total_duration": response_json['total_duration'],
        'load_duration': response_json['load_duration'],
        'prompt_eval_count': response_json['prompt_eval_count'],
        'prompt_eval_duration': response_json['prompt_eval_duration'],
        'eval_count': response_json['eval_count'],
        'eval_duration': eval_duration,
        'tokens_per_second': response_json['eval_count'] / (eval_duration / 1e9)
                             if response_json['done'] and eval_duration else None
    }


def chat(model, messages, temperature, seed):
    # Qwen3 needs think=False to skip its reasoning block; models without
    # thinking support (e.g. Llama 3.1) can reject the parameter, so retry without it.
    options = {'temperature': temperature, 'seed': seed}
    try:
        return client.chat(model=model, messages=messages, options=options,
                           think=False, stream=False)
    except ResponseError as e:
        if 'think' not in str(e).lower():
            raise
        return client.chat(model=model, messages=messages, options=options,
                           stream=False)


def build_prompt(participant_info, day_values, tasks_to_include):
    prompt = (f"Given the user's profile as: {participant_info['age']}-year-old, "
              f"sex: {participant_info['gender']} and height: {participant_info['height']} cm, "
              f"The recorded data from today is:")
    for task in tasks_to_include:
        if task in day_values:
            value = day_values[task]
            if task == "sleep_minutes" and value is not None:
                value = round(value / 60, 1)  # Convert minutes to hours
            prompt += f"\n{SENTENCE_FOR_TASKS[task]}: {value}"
    prompt += "\nWhat is the predicted stress level?"
    prompt += "\nScore 3 is normal, and 1-2 are scores below normal, and 4-5 are scores above normal."
    prompt += "\nThe response should be a single discrete integer value. Use the following format to produce output:\n\"The predicted stress level is [Your response here]\""
    return prompt


def run_model(args, model, participant_task_data, participant_info):
    print(f"Starting model {model}...")
    model_start = time.time()

    task_path_to_write = create_task_dir(args, model)
    interval_path_to_write = create_interval_dir(args, task_path_to_write)
    file_path = os.path.join(interval_path_to_write, f'p{args.participant_number:02d}_T{args.temperature}.json')

    tasks_to_include = []
    if args.add_objective:
        tasks_to_include += OBJECTIVE_DATA
    if args.add_subjective:
        tasks_to_include += SUBJECTIVE_DATA

    response_data = []
    for day_data, day_values in participant_task_data.items():
        day_start = time.time()
        print(f"[{model}] Processing data for day: {day_data}. Time elapsed so far: {day_start - start_time:.2f} seconds")
        prompt = build_prompt(participant_info, day_values, tasks_to_include)
        messages = [
            {'role': 'system', 'content': INITIAL_PROMPT},
            {'role': 'user', 'content': prompt},
        ]

        response_json = chat(model, messages, args.temperature, args.seed)

        response_entry = {
            "response": {
                "predicted_day": day_data,
                "created_at": response_json['created_at'],
                "prompt": prompt,
                "response": response_json['message']['content'],
                "stress_ground_truth": day_values.get('stress_level'),
                "generationCompletionInformation": generation_info(response_json)
            }
        }
        # Kept as a one-element list so the output layout matches ollama_api.py
        response_data.append([response_entry])
        print(f"[{model}] Time taken for day {day_data}: {time.time() - day_start:.2f} seconds")

    settings = {"settings": {
        "model": model,
        "add_subjective": args.add_subjective,
        "add_objective": args.add_objective,
        "temperature": args.temperature,
        "seed": args.seed,
        "interval": args.interval,
        "participant_id": f"p{args.participant_number:02d}"
    }}
    # The system prompt is now sent with every request instead of in a separate call
    initial_prompt = {"initial_prompt": {"role": "system", "prompt": INITIAL_PROMPT}}

    merged_data = settings | initial_prompt | {"responses": response_data}
    with open(file_path, 'w') as f:
        json.dump(merged_data, f, indent=2)
    print(f"[{model}] Wrote {file_path} in {time.time() - model_start:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict daily stress scores with Ollama models")
    parser.add_argument('--participant_number', type=int, required=True, help='Participant number (e.g., 1 for p01)')
    parser.add_argument('--models', type=str, nargs='+', required=True,
                        help='One or more Ollama model tags, e.g. qwen3:8b llama3.1:8b qwen3:14b')
    parser.add_argument('--add_subjective', action='store_true', help='Add subjective data to the prompt')
    parser.add_argument('--add_objective', action='store_true', help='Add objective data to the prompt')
    parser.add_argument("--interval", type=str, choices=["1d", "1w", "2w", "1m"], default="1d",
        help="Output folder label only; predictions are always made per day"
    )
    parser.add_argument('--temperature', type=float, default=0.7, help='Temperature for response randomness')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    args = parser.parse_args()

    if not (args.add_subjective or args.add_objective):
        print("Please add at least one of --add_subjective or --add_objective flags.")
        exit(1)

    participant_id = f'p{args.participant_number:02d}'
    with open(f'./{participant_id}_daily_summary.json', 'r') as f:
        participant_task_data = json.load(f)

    with open('./participants.json', 'r') as f:
        participants = json.load(f)
    participant_info = participants[participant_id]

    for model in args.models:
        run_model(args, model, participant_task_data, participant_info)

    print(f"Total time elapsed for all models: {time.time() - start_time:.2f} seconds")

# Example usage:
# python ollama_api_v2.py --participant_number 1 --models qwen3:8b llama3.1:8b qwen3:14b --add_subjective --add_objective --temperature 0.7 --seed 42
