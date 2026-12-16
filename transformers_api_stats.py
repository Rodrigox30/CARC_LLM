import os
import json
import argparse
import statistics
import time
from datetime import datetime, timezone

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, LogitsProcessor,
                          LogitsProcessorList, set_seed)

INITIAL_PROMPT = (
                  "You are a personalized healthcare agent "
                  "trained to predict stress score which ranges from 1 to "
                  "5 based on physiological data and user information."
                  )

OBJECTIVE_DATA = ["steps", "calories", "resting_heart_rate", "sleep_minutes"]
SUBJECTIVE_DATA = ["mood", "sleep_quality", "fatigue"]
# Statistical-summary runs go in their own subfolder so they never overwrite the raw-string runs
EVALUATION_PATH = './evaluation'
STRATEGY_DIR = 'statistical'
INTERVAL_MAP = {
        "1d": "1_day",
        "1w": "1_week",
        "2w": "2_weeks",
        "1m": "1_month"
    }
# Number of days of data in each sliding window; the window advances one day per prediction
INTERVAL_DAYS = {
        "1d": 1,
        "1w": 7,
        "2w": 14,
        "1m": 30
    }

SENTENCE_FOR_TASKS = {
    "steps": "Steps",
    "calories": "Burned Calories in kcal",
    "resting_heart_rate": "Resting HeartRate in Beats per minute",
    "sleep_minutes": "Sleep in Hours",
    "fatigue": "Fatigue (Out of 5)",
    "mood": "Mood (Out of 5)",
    "sleep_quality": "Sleep Quality (Out of 5)"
}


def create_task_dir(args, model):

    model_dir = os.path.join(EVALUATION_PATH, model, STRATEGY_DIR)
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


def create_interval_dir(interval, base_path):

    interval_dir = os.path.join(base_path, INTERVAL_MAP[interval])
    os.makedirs(interval_dir, exist_ok=True)
    return interval_dir


def generation_info(response_json):
    # All durations are in nanoseconds, matching Ollama's output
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


def load_model(model_path):
    load_start = time.perf_counter_ns()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto", device_map="auto")
    model.eval()
    return tokenizer, model, time.perf_counter_ns() - load_start


class FirstTokenTimer(LogitsProcessor):
    # generate() calls logits processors right after the prompt forward pass,
    # so the first call marks the end of prompt processing
    def __init__(self):
        self.first_call = None

    def __call__(self, input_ids, scores):
        if self.first_call is None:
            self.first_call = time.perf_counter_ns()
        return scores


def chat(tokenizer, model, messages, temperature, seed, max_new_tokens):
    # enable_thinking=False makes Qwen3 skip its reasoning block; chat templates
    # without that variable (e.g. Llama 3.1) simply ignore it
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    prompt_len = inputs['input_ids'].shape[1]

    # Temperature 0 means greedy decoding, as in Ollama
    sampling = {'do_sample': True, 'temperature': temperature} if temperature > 0 else {'do_sample': False}
    set_seed(seed)
    created_at = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter_ns()
    timer = FirstTokenTimer()
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                logits_processor=LogitsProcessorList([timer]), **sampling)
    end = time.perf_counter_ns()

    new_tokens = output[0][prompt_len:]
    first_token = timer.first_call or end
    # Same fields as an Ollama chat response so the output JSON keeps its layout
    return {
        'created_at': created_at,
        'message': {'role': 'assistant',
                    'content': tokenizer.decode(new_tokens, skip_special_tokens=True).strip()},
        'done': True,
        'total_duration': end - start,
        'load_duration': 0,
        'prompt_eval_count': prompt_len,
        'prompt_eval_duration': first_token - start,
        'eval_count': len(new_tokens),
        'eval_duration': end - first_token,
    }


def numeric_value(task, value):
    if task == "sleep_minutes":
        return value / 60  # Convert minutes to hours
    return value


def format_stats(values):
    # Statistics over the recorded (non-missing) days only. With no recorded days,
    # avg and std are 0.00 and min/max are NaN
    if not values:
        return '{"avg": 0.00, "std": 0.00, "min": NaN, "max": NaN}'
    return (f'{{"avg": {statistics.mean(values):.2f}, "std": {statistics.pstdev(values):.2f}, '
            f'"min": {min(values):.2f}, "max": {max(values):.2f}}}')


def format_summary(window, tasks_to_include):
    # One line per task with avg, population std, min and max over every day in the window,
    # including the day being predicted (same days the raw-string prompt shows)
    lines = ""
    for task in tasks_to_include:
        values = [numeric_value(task, day_values[task]) for _, day_values in window
                  if day_values.get(task) is not None]
        lines += f"{SENTENCE_FOR_TASKS[task]}: {format_stats(values)}.\n"
    return lines


def build_prompt(participant_info, window, tasks_to_include, interval):
    # window is a list of (date, values) pairs, oldest first; the last day is the one predicted
    prompt = (f"Given the user's profile as age: {{{participant_info['age']}}}-year-old, "
              f"sex: {{{participant_info['gender']}}} and height: {{{participant_info['height']}}} cm\n\n")
    if len(window) == 1:
        prompt += "The recorded data from today is:\n\n"
    else:
        interval_label = INTERVAL_MAP[interval].replace("_", "-")
        prompt += f"The recorded data from the past {interval_label} ({len(window)} days) is:\n\n"
    prompt += format_summary(window, tasks_to_include)
    prompt += "\n\nWhat is the predicted stress level between 1 and 5?"
    prompt += "\n\nScore 3 is normal, and 1-2 are scores below normal, and 4-5 are scores above normal."
    prompt += ("\n\nThe response should be a single discrete integer value. Use the following format to produce output: "
               "\n \"The predicted stress level is [Your response here]\"\n")
    return prompt


def run_model(args, model_path, participants_data):
    # Output folders are named after the model directory, e.g. ./evaluation/Qwen3-8B/statistical/
    model_name = os.path.basename(os.path.normpath(model_path))
    tokenizer, model, load_ns = load_model(model_path)

    tasks_to_include = []
    if args.add_objective:
        tasks_to_include += OBJECTIVE_DATA
    if args.add_subjective:
        tasks_to_include += SUBJECTIVE_DATA

    # The model stays loaded across participants and intervals; only the first run reports the load time
    for participant_number, participant_task_data, participant_info in participants_data:
        for interval in args.interval:
            run_interval(args, participant_number, interval, model_name, model_path, tokenizer, model,
                         load_ns, tasks_to_include, participant_task_data, participant_info)
            load_ns = 0

    # Free GPU memory before the next model is loaded
    del model
    torch.cuda.empty_cache()


def run_interval(args, participant_number, interval, model_name, model_path, tokenizer, model,
                 load_ns, tasks_to_include, participant_task_data, participant_info):
    task_path_to_write = create_task_dir(args, model_name)
    interval_path_to_write = create_interval_dir(interval, task_path_to_write)
    file_path = os.path.join(interval_path_to_write, f'p{participant_number:02d}_T{args.temperature}.json')

    # Slide a window of window_size days forward one day at a time; the first prediction
    # is the first day that has a full window of history behind it
    days = list(participant_task_data.items())
    window_size = INTERVAL_DAYS[interval]
    windows = [days[end - window_size:end] for end in range(window_size, len(days) + 1)]

    settings = {"settings": {
        "model": model_name,
        "model_path": model_path,
        "add_subjective": args.add_subjective,
        "add_objective": args.add_objective,
        "temperature": args.temperature,
        "seed": args.seed,
        "interval": interval,
        "window_days": window_size,
        "prompting_strategy": "Statistical Summary",
        "participant_id": f"p{participant_number:02d}"
    }}
    # The system prompt is sent with every request instead of in a separate call
    initial_prompt = {"initial_prompt": {"role": "system", "prompt": INITIAL_PROMPT}}

    response_data = []
    for window in windows[:args.max_days]:
        day_data, day_values = window[-1]
        prompt = build_prompt(participant_info, window, tasks_to_include, interval)
        messages = [
            {'role': 'system', 'content': INITIAL_PROMPT},
            {'role': 'user', 'content': prompt},
        ]

        # One entry per seed in the day's list, like the repeated runs in ollama_api.py
        iteration_list = []
        for seed in args.seed:
            response_json = chat(tokenizer, model, messages, args.temperature, seed, args.max_new_tokens)
            # Like Ollama, report the model load on the first request only
            response_json['load_duration'], load_ns = load_ns, 0
            response_json['total_duration'] += response_json['load_duration']

            iteration_list.append({
                "response": {
                    "predicted_day": day_data,
                    "window_start": window[0][0],
                    "seed": seed,
                    "created_at": response_json['created_at'],
                    "prompt": prompt,
                    "response": response_json['message']['content'],
                    "stress_ground_truth": day_values.get('stress_level'),
                    "generationCompletionInformation": generation_info(response_json)
                }
            })
        response_data.append(iteration_list)

        # Rewrite the file after every day so a killed job keeps the days already done
        merged_data = settings | initial_prompt | {"responses": response_data}
        with open(file_path, 'w') as f:
            json.dump(merged_data, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict daily stress scores with Hugging Face transformers models "
                                                 "from statistical summaries (mean, std, min, max) of each window")
    parser.add_argument('--participant_number', type=int, nargs='+', required=True,
                        help='One or more participant numbers (e.g., 1 for p01), run in order with the model loaded once')
    parser.add_argument('--models', type=str, nargs='+', required=True,
                        help='One or more Hugging Face model directories (or hub IDs), e.g. /path/to/Qwen3-8B')
    parser.add_argument('--add_subjective', action='store_true', help='Add subjective data to the prompt')
    parser.add_argument('--add_objective', action='store_true', help='Add objective data to the prompt')
    parser.add_argument("--interval", type=str, nargs='+', choices=["1d", "1w", "2w", "1m"],
        default=["1d", "1w", "2w", "1m"],
        help="One or more intervals, run in order with the model loaded once; days summarized in each prompt "
             "(1d=1, 1w=7, 2w=14, 1m=30); the window slides one day per prediction"
    )
    parser.add_argument('--temperature', type=float, default=0.7, help='Temperature for response randomness (0 = greedy)')
    parser.add_argument('--seed', type=int, nargs='+', default=[42],
                        help='One or more random seeds; each day is run once per seed and saved in the same file')
    parser.add_argument('--max_new_tokens', type=int, default=64, help='Maximum tokens to generate per day')
    parser.add_argument('--max_days', type=int, default=None, help='Only process the first N windows (for testing)')
    args = parser.parse_args()

    if not (args.add_subjective or args.add_objective):
        print("Please add at least one of --add_subjective or --add_objective flags.")
        exit(1)

    with open('./participants.json', 'r') as f:
        participants = json.load(f)

    # Load every participant's data up front so a missing file fails before the model loads
    participants_data = []
    for participant_number in args.participant_number:
        participant_id = f'p{participant_number:02d}'
        with open(f'./{participant_id}_daily_summary.json', 'r') as f:
            participant_task_data = json.load(f)
        participant_info = participants[participant_id]
        participants_data.append((participant_number, participant_task_data, participant_info))

    for model_path in args.models:
        run_model(args, model_path, participants_data)

# Example usage:
# python transformers_api_stats.py --participant_number 1 --models /path/to/Qwen3-8B --add_subjective --add_objective --temperature 0.7 --seed 42 --max_days 1
