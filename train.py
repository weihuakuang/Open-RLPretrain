from verl import GRPOTrainer, RLConfig

def prefix_reward(prediction_bytes, ground_truth_bytes, valid_token_ends):
    L = len(prediction_bytes)
    if L in valid_token_ends and ground_truth_bytes[:L] == prediction_bytes:
        return 1
    return 0

config = RLConfig(
    actor_model="deepseek-ai/deepseek-r1-distill-qwen-14b",
    critic_model="deepseek-ai/deepseek-r1-distill-qwen-14b",
    learning_rate=1e-6,
    rollout_num=8,
    batch_size=256,
    max_prompt_len=4096,
    max_response_len=8192,
    temperature=0.8,
    entropy_coef=0.0
)

trainer = GRPOTrainer(config)
trainer.train(reward_fn=prefix_reward)
