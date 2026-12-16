import argparse
import json
import os
import time
from datetime import datetime, timezone

from google import genai


INITIAL_PROMPT = (
    "You are a personalized healthcare agent "
    "trained to predict stress score which ranges from 1 to "
    "5 based on physiological data and user information."
)

OBJECTIVE_DATA = ["steps", "calories", "resting_heart_rate", "sleep_minutes"]
SUBJECTIVE_DATA = ["fatigue", "mood", "sleep_quality"]
EVALUATION_PATH = "./evaluation"
INTERVAL_DIR = "1_day"
TEMPERATURES = [0.0]
PARTICIPANTS = [1, 7, 10, 11]

SENTENCE_FOR_TASKS = {
    "steps": "Steps",
    "calories": "Burned Calories in kcal",
    "resting_heart_rate": "Resting heart rate in bpm",
    "sleep_minutes": "Sleep in Hours",
    "fatigue": "Fatigue (Out of 5)",
    "mood": "Mood (Out of 5)",
    "sleep_quality": "Sleep Quality (Out of 5)",
}

start_time = time.time()


def sanitize_model_name(model_name):
    return model_name.replace("/", "_")


def load_env_file(env_path=".env"):
    if not os.path.exists(env_path):
        return

    with open(env_path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_client():
    load_env_file()

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set. Add it to your environment or .env file.")

    return genai.Client(api_key=api_key)


def create_task_dir(model_name, add_subjective, add_objective):
    model_dir = os.path.join(EVALUATION_PATH, sanitize_model_name(model_name))
    os.makedirs(model_dir, exist_ok=True)

    if add_subjective and add_objective:
        task_dir = os.path.join(model_dir, "subjective_objective")
    elif add_subjective:
        task_dir = os.path.join(model_dir, "subjective")
    elif add_objective:
        task_dir = os.path.join(model_dir, "objective")
    else:
        raise ValueError("Please add at least one of --add_subjective or --add_objective flags.")

    os.makedirs(task_dir, exist_ok=True)
    return task_dir


def create_interval_dir(base_path):
    interval_dir = os.path.join(base_path, INTERVAL_DIR)
    os.makedirs(interval_dir, exist_ok=True)
    return interval_dir


def select_tasks(add_subjective, add_objective):
    if add_objective and add_subjective:
        return OBJECTIVE_DATA + SUBJECTIVE_DATA
    if add_objective:
        return OBJECTIVE_DATA
    if add_subjective:
        return SUBJECTIVE_DATA
    raise ValueError("Please add at least one of --add_subjective or --add_objective flags.")


def build_prompt(participant_info, participant_day_data, tasks_to_include):
    prompt = (
        f"Given the user's profile as: {participant_info['age']}-year-old, "
        f"sex: {participant_info['gender']} and height: {participant_info['height']} cm, "
        f"The recorded data from today is:"
    )

    for task in tasks_to_include:
        if task not in participant_day_data:
            continue

        entry = participant_day_data[task]
        if task == "sleep_minutes":
            value = round(float(entry) / 60, 2) if entry is not None else None
        else:
            value = entry

        prompt += f"\n{SENTENCE_FOR_TASKS[task]}: {value}"

    prompt += "\nWhat is the predicted stress level?"
    prompt += "\nScore 3 is normal, and 1-2 are scores below normal, and 4-5 are scores above normal."
    prompt += (
        '\nThe response should be a single discrete integer value. Use the following format to produce output:\n'
        '"The predicted stress level is [Your response here]"'
    )
    return prompt


def get_response_text(response):
    response_text = getattr(response, "text", None)
    if response_text:
        return response_text

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        return "".join(getattr(part, "text", "") for part in parts)

    return ""


def get_generation_info(response):
    usage = getattr(response, "usage_metadata", None)
    return {
        "prompt_token_count": getattr(usage, "prompt_token_count", None),
        "candidates_token_count": getattr(usage, "candidates_token_count", None),
        "total_token_count": getattr(usage, "total_token_count", None),
        "model_version": getattr(response, "model_version", None),
    }


def generate_gemini_response(client, model_name, prompt, temperature):
    return client.models.generate_content(
        model=model_name,
        contents=prompt,
        config={"temperature": temperature},
    )


def main(args):
    client = load_client()

    participant_id = f"p{args.participant_number:02d}"
    participant_data_file = f"./p{args.participant_number:02d}_daily_summary.json"
    participant_info_file = "./participants.json"

    with open(participant_data_file, "r") as f:
        participant_task_data = json.load(f)

    with open(participant_info_file, "r") as f:
        participants = json.load(f)

    participant_info = participants[participant_id]
    tasks_to_include = select_tasks(args.add_subjective, args.add_objective)

    for temp in TEMPERATURES:
        task_path_to_write = create_task_dir(args.model, args.add_subjective, args.add_objective)
        interval_path_to_write = create_interval_dir(task_path_to_write)
        file_path = os.path.join(interval_path_to_write, f"p{args.participant_number:02d}_T{temp}.json")

        print(f"Starting Gemini evaluation for {participant_id} at temperature {temp}")

        initial_response = generate_gemini_response(client, args.model, INITIAL_PROMPT, temp)
        initial_prompt = {
            "initial_prompt": {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "prompt": INITIAL_PROMPT,
                "response": get_response_text(initial_response),
                "generationCompletionInformation": get_generation_info(initial_response),
            }
        }

        response_data = []
        for day_data in participant_task_data.keys():
            start_time_elapsed = time.time() - start_time
            print(
                f"Processing data for day: {day_data}. Time elapsed so far: {start_time_elapsed:.2f} seconds"
            )

            prompt = build_prompt(participant_info, participant_task_data[day_data], tasks_to_include)
            iteration_list = []

            response = generate_gemini_response(client, args.model, prompt, temp)
            iteration_list.append(
                {
                    "response": {
                        "predicted_day": day_data,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "prompt": prompt,
                        "response": get_response_text(response),
                        "stress_ground_truth": participant_task_data[day_data]["stress_level"],
                        "generationCompletionInformation": get_generation_info(response),
                    }
                }
            )
            print(get_response_text(response))

            response_data.append(iteration_list)

        merged_data = {
            "settings": {
                "model": args.model,
                "add_subjective": args.add_subjective,
                "add_objective": args.add_objective,
                "temperature": temp,
                "participant_id": participant_id,
                "interval": INTERVAL_DIR,
            },
            **initial_prompt,
            "responses": response_data,
        }

        with open(file_path, "w") as f:
            json.dump(merged_data, f, indent=2)

        print(f"Wrote results to {file_path}")

    total_elapsed = time.time() - start_time
    print(f"Total time elapsed for all predictions: {total_elapsed:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gemini evaluation script")
    parser.add_argument("--participant_number", type=int, required=True, help="Participant number (e.g., 1 for p01)")
    parser.add_argument("--model", type=str, required=True, help="Gemini model to use")
    parser.add_argument("--add_subjective", action="store_true", help="Add subjective data to the prompt")
    parser.add_argument("--add_objective", action="store_true", help="Add objective data to the prompt")
    args = parser.parse_args()

    main(args)