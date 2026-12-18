import gymnasium as gym

gym.register(
    id="Unitree-G1-29dof-Velocity-SonicCompatible",
    entry_point=f"{__name__}.sonic_compatible_velocity_env_cfg:SonicCompatibleVelocityEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sonic_compatible_velocity_env_cfg:SonicCompatibleVelocityEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.sonic_compatible_velocity_env_cfg:SonicCompatibleVelocityPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.sonic_compatible_velocity_env_cfg:SonicCompatibleVelocityRunnerCfg",
    },
)
