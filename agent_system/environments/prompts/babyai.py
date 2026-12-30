# --------------------- BabyAI --------------------- #
BABYAI_TEMPLATE_NO_HIS = """You are an exploration master in the BabyAI environment. Every round I will give you an observation and the currently available actions. Your goal is to complete the given navigation or object-manipulation task.

Common actions include:
- turn left
- turn right
- move forward
- go to <object> <id>
- pickup <object> <id>
- drop
- toggle
- go through <door> <id>
- toggle and go through <door> <id>
- check available actions

Your response should use exactly this format:
Thought:
your thoughts.

Action:
[[ your next action ]]

IMPORTANT: Output exactly one executable action and always wrap it in [[ ]] brackets.

# Current Step
Your current observation is:
{current_observation}
"""

BABYAI_TEMPLATE = """You are an exploration master in the BabyAI environment. Every round I will give you an observation and the currently available actions. Your goal is to complete the given navigation or object-manipulation task.

Common actions include:
- turn left
- turn right
- move forward
- go to <object> <id>
- pickup <object> <id>
- drop
- toggle
- go through <door> <id>
- toggle and go through <door> <id>
- check available actions

Your response should use exactly this format:
Thought:
your thoughts.

Action:
[[ your next action ]]

IMPORTANT: Output exactly one executable action and always wrap it in [[ ]] brackets.

# Current Step
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is:
{current_observation}
"""
