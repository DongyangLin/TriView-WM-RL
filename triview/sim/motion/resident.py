"""Keep the native MotionLib API, but page in full-skeleton exports only on demand."""

from gear_sonic.utils.motion_lib.motion_lib_robot import MotionLibRobot


class TrainingMotionLib(MotionLibRobot):
    # The live controller reads the reduced 14-body tensors in Isaac Lab order.
    auxiliary_fields = frozenset(
        (
            "body_pos_w_full",
            "body_quat_w_full",
            "body_lin_vel_w_full",
            "body_ang_vel_w_full",
            "body_pos_b",
            "_motion_aa",
            "root_linv_vel_w",
            "root_ang_vel_w",
        )
    )

    def park_auxiliary(self):
        host = self.__dict__.setdefault("_host_fields", {})
        for name in self.auxiliary_fields:
            value = self.__dict__.get(name)
            if value is not None:
                host[name] = value.cpu()
                del self.__dict__[name]

    def __getattr__(self, name):
        host = self.__dict__.get("_host_fields")
        if host is None or name not in host:
            raise AttributeError(name)
        value = host[name].to(self._device)
        setattr(self, name, value)
        del host[name]
        return value
