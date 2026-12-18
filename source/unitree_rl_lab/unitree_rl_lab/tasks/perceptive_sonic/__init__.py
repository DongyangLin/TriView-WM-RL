"""Training, evaluation and recording tasks for retained experiments."""

import gymnasium as gym

gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-DecoderFineTune-F",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1EnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1EvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1RecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:PaperBaseline1DecoderFineTuneFRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-PaperBaseline1-Legacy25Eval",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_student_cfg:PerceptiveSonicStudentRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-ActionDynamics-AngVel",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PaperBaseline1ActionDynamicsAngVelEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PaperBaseline1ActionDynamicsAngVelEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PaperBaseline1ActionDynamicsAngVelRecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:PaperBaseline1ActionDynamicsAngVelRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-ActionDynamics-AngVel-NoHRef",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PaperBaseline1ActionDynamicsAngVelEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PaperBaseline1ActionDynamicsAngVelEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PaperBaseline1ActionDynamicsAngVelRecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:PaperBaseline1ActionDynamicsAngVelNoHRefRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoSidecarCosts",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1NoSidecarCostsEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1NoSidecarCostsEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1NoSidecarCostsRecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:Paper_baseline1NoSidecarCostsRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Teacher-ActionDynamics-OneSidedContact-FTerrain",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PaperActionDynamicsFTerrainEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PerceptiveSonicActionDynamicsOneSidedContactEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PerceptiveSonicActionDynamicsOneSidedContactRecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:PaperActionDynamicsFTerrainRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoSwept",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1NoSweptEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1NoSweptEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1NoSweptRecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:Paper_baseline1NoSweptRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-PaperBaseline1-Blind",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperBlindStudentEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperBlindStudentEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperBlindStudentEvalEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_student_cfg:PaperBlindStudentRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-PaperBaseline1-DepthZero",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperDepthZeroEvalEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperDepthZeroEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperDepthZeroEvalEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_student_cfg:PaperBlindStudentRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-FlattenMLP",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1EnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1EvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1RecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:PaperFlattenMLPRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1EnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1EvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1RecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:Paper_baseline1RunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoHRef",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1EnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1EvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:Paper_baseline1RecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:PaperBaseline1NoHRefRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1-NoHRef-ActionDynamics",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PaperBaseline1NoHRefActionDynamicsEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PaperBaseline1NoHRefActionDynamicsEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PaperBaseline1NoHRefActionDynamicsRecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:PaperBaseline1NoHRefActionDynamicsRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PerceptiveSonicTeacherEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PerceptiveSonicTeacherEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PerceptiveSonicTeacherRecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:PerceptiveSonicTeacherRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050-BaselineETerrain",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PerceptiveSonicBaselineETerrainEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PerceptiveSonicTeacherEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PerceptiveSonicTeacherRecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:PerceptiveSonicTeacherRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-DeltaA-Intent-R3A-KBUnified-Sidecar-PosTrack-R0-D2c-FootQ-PathProg050-BaselineETerrain-SweptClearance",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PerceptiveSonicBaselineESweptEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PerceptiveSonicTeacherEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_env_cfg:PerceptiveSonicTeacherRecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg:PerceptiveSonicTeacherSweptRunnerCfg",
    },
)
gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-PosTrack-R0-D2c-PathProg050-DAgger-Tok10Temporal",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PerceptiveSonicStudentEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PerceptiveSonicStudentEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PerceptiveSonicStudentRecordEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_student_cfg:PerceptiveSonicStudentRunnerCfg",
    },
)


gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-Diffusion",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:DiffusionStudentEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_student_cfg:DiffusionStudentRunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-Diffusion-FTTeacher",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:DiffusionStudentEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_student_cfg:DiffusionFTStudentRunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-MLP-FTTeacher",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:DiffusionStudentEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_student_cfg:MLPFTStudentRunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-MLP-NoHRef-FTTeacher",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:DiffusionStudentEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_student_cfg:NoHRefMLPFTStudentRunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-Diffusion-NoHRef-FTTeacher",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:DiffusionStudentEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_student_cfg:NoHRefDiffusionFTStudentRunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-PaperBaseline1-Legacy25",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthTrainEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_student_cfg:StudentFTok10Camera30HzDAggerRunnerCfg",
    },
)


gym.register(
    id="Unitree-G1-29dof-Perceptive-Sonic-Depth-Student-PaperBaseline1-NoSpatialToken",
    entry_point="unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthTrainEnvCfg",
        "eval_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "record_env_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.perceptive_sonic_student_env_cfg:PaperStudentFLegacyDepthEvalEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_student_cfg:PaperNoSpatialTokenStudentRunnerCfg",
    },
)
