import gymnasium as gym

# 1. 核心导入：从你刚刚建立的铁蛋专属配置表里导入类！
# (医师注：虽然类名可能还带有 Go2，但这已经不重要了，它们内部的基因已经是纯粹的铁蛋了)
from .cyberdog2_base_cfg import Go2BaseRoughEnvCfg, Go2BaseRoughEnvCfg_PLAY, Go2RoughPPORunnerCfg

##
# Register Gym environments.
##

# 2. 强行给铁蛋上户口！
gym.register(
    id="cyberdog2_base",  # <--- 以后在终端里用于训练的专属召唤代号！
    entry_point="omni.isaac.lab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": Go2BaseRoughEnvCfg,
        "rsl_rl_cfg_entry_point": Go2RoughPPORunnerCfg,
    },
)

gym.register(
    id="cyberdog2_base_play", # <--- 用于测试/把玩模式的专属代号
    entry_point="omni.isaac.lab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": Go2BaseRoughEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": Go2RoughPPORunnerCfg,
    },
)

# (vision 相关的注册已被切除，防止引发并发症)
