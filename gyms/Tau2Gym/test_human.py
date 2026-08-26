import os

os.environ.setdefault("OPENAI_API_KEY", "dummy")
# 默认走本地 hy3 代理（跟评测/Phase0验证同一套），也可用环境变量覆盖为真实端点。
os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:8600/v1")


if __name__ == "__main__":
    import tau2gym

    config = tau2gym.get_default_config()
    config.data_mode = "single"
    # data_source 格式："domain:split:task_id"（见 tau2gym/config.py 注释）
    config.data_source = "retail:test:0"
    config.task_category = "retail"
    config.user_model = "hy3"
    config.verbose = True
    env = tau2gym.Tau2Env(config)
    obs, info = env.reset()
    print("Observation: ", obs["feedback"])

    while True:
        print("Choose from 1: search, 2: interact, 3: answer")
        human_input = input()
        human_input = int(human_input)
        print("Give me the contents")
        contents = input()
        if human_input == 1:
            string_to_send = f"[search] {contents}"
        elif human_input == 2:
            string_to_send = f"[interact] {contents}"
        elif human_input == 3:
            string_to_send = f"[answer] {contents}"
        else:
            print("Invalid input")
            continue
        observation, reward, terminated, truncated, info = env.step(string_to_send)
        feedback = observation["feedback"]
        print("Feedback: ", feedback)
        print("Reward: ", reward)
        print("--------------------------------")

        if terminated or truncated:
            print("Episode finished")
            break
    env.close()
