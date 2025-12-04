import anthropic
from openai import OpenAI
import json
import time
import os
import random
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter

# Load API keys from environment
claude_client = anthropic.Anthropic(api_key=os.getenv("CLAUDE_API_KEY"))
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def load_system_prompt(prompt_file: str = "CLAUDE.md") -> str:
    """Load system prompt from file if it exists"""
    try:
        with open(prompt_file, 'r') as f:
            return f.read()
    except FileNotFoundError:
        return ""

system_prompt = load_system_prompt()

def call_model(
    messages: list[dict],
    model: str,
    system_prompt: str = "",
    max_tokens: int = 2000
) -> str:
    """Unified interface for calling different models"""
    
    if model.startswith("claude"):
        response = claude_client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system_prompt if system_prompt else anthropic.NOT_GIVEN,
            messages=messages
        )
        return response.content[0].text
    
    elif model.startswith("gpt-"):
        openai_messages = messages.copy()
        if system_prompt:
            openai_messages.insert(0, {"role": "system", "content": system_prompt})
        
        response = openai_client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=openai_messages
        )
        return response.choices[0].message.content
    
    else:
        raise ValueError(f"Unsupported model: {model}")

def generate_synthetic_training_data(
    task_description: str,
    num_examples: int = 10,
    generator_model: str = "claude-sonnet-4-20250514",
    save_path: str = None,
) -> list[dict]:
    print(f"Generating {num_examples} training examples with {generator_model}...")
    prompt = f"""Generate {num_examples} high quality training examples for this task: {task_description}
    Each example should have:
    - A clear, well-formed input/question
    - A factually correct, appropriate expected output/answer
    - Good coverage of different aspects and difficulty levels

    Return as JSON array:
    [
    {{"input": "...", "expected_output": "..."}},
    ...
    ]
    """

    response_text = call_model(
        messages=[{"role": "user", "content": prompt}],
        model=generator_model,
        max_tokens=4000,
        system_prompt=system_prompt,
    )

    # Clean json
    content = response_text.strip()
    if content.startswith("```json"):
        content = content[7:]
    if content.startswith("```"):
        content = content[3:]
    if content.endswith("```"):
        content = content[:-3]

    examples = json.loads(content.strip())
        
    # Add model info to metadata
    for example in examples:
        example['generated_by'] = generator_model
    
    # Save if path provided
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(examples, f, indent=2)
        print(f"Saved training data to {save_path}")
    
    return examples

def evaluate_synthetic_quality(
    examples: list[dict],
    judge_model: str = "claude-sonnet-4-20250514",
    save_path: str = None
) -> list[dict]:
    """Evaluate the quality of synthetic training data"""
    
    print(f"\nEvaluating {len(examples)} examples with {judge_model}...")
    
    scored = []
    for i, example in enumerate(examples):
        print(f"  {i+1}/{len(examples)}", end='\r')
        
        judge_prompt = f"""Evaluate this synthetic training example for quality:

Input: {example['input']}
Expected Output: {example['expected_output']}

Rate on these criteria:
1. Question clarity: Is the input clear, unambiguous, and well-formed?
2. Answer correctness: Is the expected output factually accurate?
3. Training value: Is this a useful example (appropriate difficulty, good coverage)?
4. Overall quality: Would this be good training data?

You must return ONLY valid JSON in this exact format:
{{
  "score": 8,
  "reasoning": "Brief explanation of the rating",
  "question_quality": "clear/unclear/ambiguous",
  "answer_quality": "correct/incorrect/partially correct",
  "issues": "any specific problems found, or 'none'"
}}
"""

        try:
            response_text = call_model(
                messages=[{"role": "user", "content": judge_prompt}],
                model=judge_model,
                max_tokens=600,
                system_prompt=system_prompt
            )
            
            # Clean and extract JSON
            content = response_text.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
            
            judgment = json.loads(content)
            
            if "score" not in judgment:
                raise ValueError("Missing score field")
                
        except (json.JSONDecodeError, ValueError) as e:
            print(f"\n  Warning: Failed to parse judgment for example {i+1}")
            print(f"  Raw response: {response_text[:200]}")
            judgment = {
                "score": 0,
                "reasoning": f"Failed to parse: {str(e)}",
                "question_quality": "unknown",
                "answer_quality": "unknown",
                "issues": "Evaluation failed"
            }
        
        scored.append({
            **example,
            "evaluation": judgment,
            "evaluated_by": judge_model
        })
        
        time.sleep(0.5)
    
    print(f"  {len(examples)}/{len(examples)}")
    
    # Save if path provided
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(scored, f, indent=2)
        print(f"Saved evaluations to {save_path}")
    
    return scored

def print_quality_summary(evaluated_examples: list[dict]):
    """Print summary of synthetic data quality"""
    
    scores = [ex['evaluation']['score'] for ex in evaluated_examples]
    avg_score = sum(scores) / len(scores)
    
    generator = evaluated_examples[0]['generated_by']
    judge = evaluated_examples[0]['evaluated_by']
    
    print(f"\n{'='*60}")
    print(f"Synthetic Data Quality Report")
    print(f"{'='*60}")
    print(f"Generated by: {generator}")
    print(f"Evaluated by: {judge}")
    print(f"Total examples: {len(evaluated_examples)}")
    print(f"Average quality score: {avg_score:.1f}/10")
    print(f"{'='*60}")
    
    # Show low-scoring examples
    low_quality = [ex for ex in evaluated_examples if ex['evaluation']['score'] < 7]
    if low_quality:
        print(f"\n[!] {len(low_quality)} examples scored below 7:")
        for ex in low_quality[:3]:  # Show first 3
            print(f"\nScore: {ex['evaluation']['score']}/10")
            print(f"Input: {ex['input'][:80]}...")
            print(f"Issues: {ex['evaluation']['issues']}")
            print(f"Reasoning: {ex['evaluation']['reasoning']}")
    
    # Show high-scoring examples
    high_quality = [ex for ex in evaluated_examples if ex['evaluation']['score'] >= 9]
    if high_quality:
        print(f"\n[+] {len(high_quality)} examples scored 9 or above")

def display_random_samples(
    evaluated_examples: list[dict],
    n: int = 3,
    seed: int = None
):
    """Display N randomly sampled examples with their evaluations"""
    
    if seed is not None:
        random.seed(seed)
    
    # Sample examples
    sample_size = min(n, len(evaluated_examples))
    samples = random.sample(evaluated_examples, sample_size)
    
    print(f"\n{'='*60}")
    print(f"Random Sample of {sample_size} Examples")
    print(f"{'='*60}")
    
    for i, example in enumerate(samples, 1):
        eval_data = example['evaluation']
        
        print(f"\n{'-'*60}")
        print(f"EXAMPLE {i}")
        print(f"{'-'*60}")
        
        # Synthetic data
        print(f"\nSYNTHETIC DATA:")
        print(f"Generated by: {example['generated_by']}")
        print(f"\nInput (Question):")
        print(f"  {example['input']}")
        print(f"\nExpected Output (Answer):")
        print(f"  {example['expected_output']}")
        
        # Evaluation
        print(f"\nEVALUATION:")
        print(f"Evaluated by: {example['evaluated_by']}")
        print(f"Score: {eval_data['score']}/10")
        print(f"\nQuestion Quality: {eval_data.get('question_quality', 'N/A')}")
        print(f"Answer Quality: {eval_data.get('answer_quality', 'N/A')}")
        print(f"\nReasoning:")
        print(f"  {eval_data['reasoning']}")
        
        if eval_data.get('issues') and eval_data['issues'].lower() != 'none':
            print(f"\nIssues Found:")
            print(f"  {eval_data['issues']}")
    
    print(f"\n{'='*60}\n")

def display_samples_by_quality(
    evaluated_examples: list[dict],
    quality: str = "high",  # "high", "medium", "low"
    n: int = 3
):
    """Display samples filtered by quality tier"""
    
    if quality == "high":
        filtered = [ex for ex in evaluated_examples if ex['evaluation']['score'] >= 9]
        title = "High Quality Examples (9-10)"
    elif quality == "low":
        filtered = [ex for ex in evaluated_examples if ex['evaluation']['score'] < 6]
        title = "Low Quality Examples (<6)"
    else:  # medium
        filtered = [ex for ex in evaluated_examples if 6 <= ex['evaluation']['score'] < 9]
        title = "Medium Quality Examples (6-8)"
    
    if not filtered:
        print(f"\n[!] No {quality} quality examples found")
        return
    
    sample_size = min(n, len(filtered))
    samples = random.sample(filtered, sample_size)
    
    print(f"\n{'='*60}")
    print(title)
    print(f"{'='*60}")
    
    for i, example in enumerate(samples, 1):
        eval_data = example['evaluation']
        print(f"\n{'-'*60}")
        print(f"EXAMPLE {i} - Score: {eval_data['score']}/10")
        print(f"{'-'*60}")
        print(f"\nInput: {example['input']}")
        print(f"Expected: {example['expected_output']}")
        print(f"\nReasoning: {eval_data['reasoning']}")
        if eval_data.get('issues', 'none').lower() != 'none':
            print(f"Issues: {eval_data['issues']}")

def plot_quality_analysis(
    evaluated_examples: list[dict],
    save_path: str = None
):
    """Generate simple quality analysis plots"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Extract data
    scores = [ex['evaluation']['score'] for ex in evaluated_examples]
    question_qualities = [ex['evaluation'].get('question_quality', 'unknown') 
                         for ex in evaluated_examples]
    answer_qualities = [ex['evaluation'].get('answer_quality', 'unknown') 
                       for ex in evaluated_examples]
    
    # 1. Score Distribution
    axes[0, 0].hist(scores, bins=10, range=(0, 10))
    axes[0, 0].axvline(np.mean(scores), color='red', linestyle='--')
    axes[0, 0].set_xlabel('Score')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Score Distribution')
    
    # 2. Quality Tiers
    high = sum(1 for s in scores if s >= 9)
    medium = sum(1 for s in scores if 6 <= s < 9)
    low = sum(1 for s in scores if s < 6)
    axes[0, 1].bar(['High\n(9-10)', 'Medium\n(6-8)', 'Low\n(<6)'], [high, medium, low])
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Quality Tiers')
    
    # 3. Question Quality
    q_counts = Counter(question_qualities)
    axes[1, 0].bar(q_counts.keys(), q_counts.values())
    axes[1, 0].set_xlabel('Question Quality')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Question Quality')
    
    # 4. Answer Quality
    a_counts = Counter(answer_qualities)
    axes[1, 1].bar(a_counts.keys(), a_counts.values())
    axes[1, 1].set_xlabel('Answer Quality')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Answer Quality')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Saved plot to {save_path}")
    
    plt.show()

def plot_generator_comparison(
    all_results: dict[str, list[dict]],
    save_path: str = None
):
    """Compare multiple generators"""
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    generators = list(all_results.keys())
    
    # 1. Average Scores
    avg_scores = []
    for gen in generators:
        scores = [ex['evaluation']['score'] for ex in all_results[gen]]
        avg_scores.append(np.mean(scores))
    
    axes[0].bar(range(len(generators)), avg_scores)
    axes[0].set_xticks(range(len(generators)))
    axes[0].set_xticklabels([g.split('-')[0] for g in generators])
    axes[0].set_ylabel('Average Score')
    axes[0].set_title('Average Quality by Generator')
    axes[0].set_ylim(0, 10)
    
    # 2. Score Distributions
    score_data = []
    for gen in generators:
        scores = [ex['evaluation']['score'] for ex in all_results[gen]]
        score_data.append(scores)
    
    axes[1].boxplot(score_data, labels=[g.split('-')[0] for g in generators])
    axes[1].set_ylabel('Score')
    axes[1].set_title('Score Distribution by Generator')
    axes[1].set_ylim(0, 10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Saved comparison plot to {save_path}")
    
    plt.show()

def plot_score_trends(
    evaluated_examples: list[dict],
    save_path: str = None
):
    """Plot scores in generation order"""
    
    fig, ax = plt.subplots(figsize=(10, 4))
    
    scores = [ex['evaluation']['score'] for ex in evaluated_examples]
    indices = range(1, len(scores) + 1)
    
    ax.plot(indices, scores, 'o-')
    ax.axhline(np.mean(scores), color='red', linestyle='--')
    ax.set_xlabel('Example Number')
    ax.set_ylabel('Score')
    ax.set_title('Quality Scores Over Generation Sequence')
    ax.set_ylim(0, 10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Saved trend plot to {save_path}")
    
    plt.show()

def generate_statistics_report(evaluated_examples: list[dict]):
    """Generate detailed statistics report"""
    
    scores = [ex['evaluation']['score'] for ex in evaluated_examples]
    
    print(f"\n{'='*60}")
    print("Statistical Summary")
    print(f"{'='*60}")
    print(f"Total examples: {len(scores)}")
    print(f"Mean score: {np.mean(scores):.2f}")
    print(f"Median score: {np.median(scores):.2f}")
    print(f"Std deviation: {np.std(scores):.2f}")
    print(f"Min score: {min(scores)}")
    print(f"Max score: {max(scores)}")
    print(f"\nPercentiles:")
    print(f"  25th: {np.percentile(scores, 25):.1f}")
    print(f"  50th: {np.percentile(scores, 50):.1f}")
    print(f"  75th: {np.percentile(scores, 75):.1f}")
    print(f"  90th: {np.percentile(scores, 90):.1f}")
    print(f"{'='*60}\n")

def compare_generators(
    task_description: str,
    generator_models: list[str],
    judge_model: str,
    num_examples: int = 5,
    output_dir: Path = Path("eval_results")
):
    """Compare synthetic data quality from different generator models"""
    
    output_dir.mkdir(exist_ok=True)
    
    all_results = {}
    
    for generator in generator_models:
        print(f"\n{'='*60}")
        print(f"Testing generator: {generator}")
        print(f"{'='*60}")
        
        # Generate data
        examples = generate_synthetic_training_data(
            task_description,
            num_examples=num_examples,
            generator_model=generator,
            save_path=output_dir / f"{generator.replace('/', '_')}_examples.json"
        )
        
        # Evaluate quality
        evaluated = evaluate_synthetic_quality(
            examples,
            judge_model=judge_model,
            save_path=output_dir / f"{generator.replace('/', '_')}_evaluated.json"
        )
        
        # Store results
        all_results[generator] = evaluated
        
        # Print summary
        print_quality_summary(evaluated)
    
    # Compare across generators
    print(f"\n{'='*60}")
    print("Generator Comparison")
    print(f"{'='*60}")
    for generator, results in all_results.items():
        avg = sum(ex['evaluation']['score'] for ex in results) / len(results)
        print(f"{generator}: {avg:.1f}/10 average")
    
    return all_results

def main():
    """Main execution"""
    
    task = "Answer questions about European geography with concise, factual responses"
    num_examples = 50
    output_dir = Path("eval_results")
    output_dir.mkdir(exist_ok=True)
    
    # Generate and evaluate
    print("=== Generating and Evaluating Synthetic Data ===")
    examples = generate_synthetic_training_data(
        task,
        num_examples=num_examples,
        generator_model="gpt-4",
        save_path=output_dir / "examples.json"
    )
    
    evaluated = evaluate_synthetic_quality(
        examples,
        judge_model="claude-sonnet-4-20250514",
        save_path=output_dir / "evaluated.json"
    )
    
    # Statistics and summaries
    print_quality_summary(evaluated)
    generate_statistics_report(evaluated)
    
    # Visualizations
    print("\nGenerating visualizations...")
    plot_quality_analysis(evaluated, save_path=output_dir / "quality_analysis.png")
    plot_score_trends(evaluated, save_path=output_dir / "score_trends.png")
    
    # Display samples
    display_random_samples(evaluated, n=3, seed=42)
    display_samples_by_quality(evaluated, quality="high", n=2)
    display_samples_by_quality(evaluated, quality="low", n=2)

if __name__ == "__main__":
    main()
