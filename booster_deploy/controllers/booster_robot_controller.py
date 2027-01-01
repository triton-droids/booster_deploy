from __future__ import annotations
import json
import logging
import math
import signal
import time
import threading
import multiprocessing as mp
from copy import deepcopy
from multiprocessing import synchronize

import numpy as np
import torch

import rclpy
from rclpy.executors import SingleThreadedExecutor, ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, HistoryPolicy
from booster_interface.msg import BoosterApiReqMsg, LowState, LowCmd, MotorCmd
from booster_interface.srv import RpcService


class _RobotModeInt:
    """Mode values used by the Booster Loco RPC API."""

    kDamping = 0
    kPrepare = 1
    kWalking = 2
    kCustom = 3


_LOC_API_CHANGE_MODE = 2000
_LOC_API_GET_STATUS = 2018
_RPC_TIMEOUT_S = 2.0
# exit_mode "auto": PREP only up to this trunk tilt and roll/pitch rate, with a /low_state this fresh.
_UPRIGHT_TILT_RAD = math.radians(30.0)
_UPRIGHT_RATE_RAD_S = 2.0
_UPRIGHT_STATE_AGE_S = 0.5
_MOTOR_PERIOD_S = 0.5  # the motors' temperatures are looked at this often

from .controller_cfg import ControllerCfg
from .base_controller import BaseController, BoosterRobot, VelocityCommand
from ..utils.synced_array import SyncedArray
from ..utils.metrics import SyncedMetrics
from ..utils.isaaclab import math as lab_math
from ..utils.remote_control_service import JoystickConfig, RemoteControlService


logger = logging.getLogger("booster_deploy")
logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")


class BoosterRobotPortal:
    synced_state: SyncedArray
    synced_command: SyncedArray
    synced_action: SyncedArray
    exit_event: synchronize.Event

    def __init__(self, cfg: ControllerCfg) -> None:
        self.cfg = cfg

        self.robot = BoosterRobot(cfg.robot)

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        if not rclpy.ok():
            rclpy.init()
        b = cfg.booster
        self.remoteControlService = RemoteControlService(JoystickConfig(
            max_vx=b.remote_max_vx, max_vy=b.remote_max_vy, max_vyaw=b.remote_max_vyaw))
        if cfg.vel_command is not None:
            full = VelocityCommand(cfg.vel_command)  # what the task's own limits leave of it
            full.set_clamped(b.remote_max_vx, b.remote_max_vy, b.remote_max_vyaw)
            print(f"Remote at full stick: vx {full.lin_vel_x:g} m/s forward, "
                  f"{-full.clamp_vx(-b.remote_max_vx):g} m/s back, vy {full.lin_vel_y:g} m/s, "
                  f"vyaw {full.ang_vel_yaw:g} rad/s")
        # Use multiprocessing.Event for inter-process communication
        self.exit_event = mp.Event()
        self.velocity_commands_enabled_event = mp.Event()
        self.task_start_event = mp.Event()
        # A kick request (keyboard 'k', remote Y) from this process's remote
        # service, for task policies with a kick (k1_bhuman_kick).
        self.kick_request_event = mp.Event()
        self.low_state_received_event = threading.Event()
        # Set by either process: leave Custom into damping, not exit_mode.
        self.safety_abort_event = mp.Event()
        # time.monotonic() of the last /low_state (the clock is shared by all processes).
        self._low_state_time = mp.Value("d", 0.0, lock=False)
        # The soccer stack: its emergency stop (-1: none received yet), and time.monotonic() of
        # the safety node's last healthy status and of the last kick request (0: none).
        self._estop = mp.Value("i", -1, lock=False)
        self._safety_time = mp.Value("d", 0.0, lock=False)
        self._init_watch()
        self._stack_kick_time = mp.Value("d", 0.0, lock=False)
        self.is_running = True
        def signal_handler(sig, frame):
            if mp.current_process().name == "MainProcess":
                print("\nKeyboard interrupt received. Shutting down...")
            self.exit_event.set()

        # Register signal handler
        signal.signal(signal.SIGINT, signal_handler)

        self._init_synced_buffer()
        self._init_metrics()

        self._cleanup_done = False
        self.inference_process = None  # Inference process reference
        self.low_cmd_publisher: rclpy.publisher.Publisher = None
        self.low_state_thread = None
        self.low_cmd_process: mp.Process | None = None

        # Initialize communication. Callbacks may start immediately and
        # reference `is_running` and `exit_event`, so ensure those are set.
        self._init_communication()

    def safety_abort(self, reason: str) -> None:
        """End the run and leave the robot in damping. Callable from both processes."""
        self.logger.error("Safety stop: %s", reason)
        self.safety_abort_event.set()
        self.exit_event.set()

    def _init_watch(self) -> None:
        # time.monotonic() of the policy process's last command; 0: no policy runs (starting, changing).
        self._step_time = mp.Value("d", 0.0, lock=False)
        # The joint whose motor is too hot or in error (-1: none), and its temperature.
        self._hot_joint = mp.Value("i", -1, lock=False)
        self._hot_temp = mp.Value("i", 0, lock=False)
        self._motor_check_at = 0.0
        self._hot_before = False
        self._bad_states = 0
        # The longest waits of the whole run (s), to judge the timeouts by.
        self._low_state_gap = mp.Value("d", 0.0, lock=False)
        self._step_gap = mp.Value("d", 0.0, lock=False)

    def step_age(self) -> float:
        """Seconds since the policy process's last command, 0 while no policy runs."""
        last = self._step_time.value
        return time.monotonic() - last if last > 0.0 else 0.0

    def _check_motors(self, motors) -> None:
        """Note a leg motor that is too hot, or any that reports an error, twice in a row."""
        b = self.cfg.booster
        now = time.monotonic()
        if b.motor_hot_c is None or now < self._motor_check_at or len(motors) < 22:
            return
        self._motor_check_at = now + _MOTOR_PERIOD_S
        limit = b.motor_hot_c if self._hot_joint.value < 0 else b.motor_cool_c
        errors = [j for j, m in enumerate(motors[:22]) if m.reserve[0] != 0]
        hot = [j for j in b.motor_hot_joints if motors[j].temperature >= limit]
        bad = errors or sorted(hot, key=lambda j: -motors[j].temperature)[:1]
        if not bad:
            if self._hot_joint.value >= 0:
                self.logger.info("Motors are cool again")
            self._hot_joint.value, self._hot_before = -1, False
        elif self._hot_before or self._hot_joint.value >= 0:
            if self._hot_joint.value < 0:
                self.logger.error("Motor of joint %d: %d C%s. Chasing and kicking stop; sit her down now",
                                  bad[0], motors[bad[0]].temperature, ", error" if errors else "")
            self._hot_temp.value, self._hot_joint.value = int(motors[bad[0]].temperature), bad[0]
        else:
            self._hot_before = True

    def low_state_age(self) -> float:
        """Seconds since the last /low_state message."""
        return time.monotonic() - self._low_state_time.value

    def _init_synced_buffer(self):
        action_dtype = np.dtype(
            [
                ("dof_target", float, (self.robot.num_joints,)),
                ("stiffness", float, (self.robot.num_joints,)),
                ("damping", float, (self.robot.num_joints,)),
            ]
        )
        self.synced_action = SyncedArray(
            "action",
            shape=(1,),
            dtype=action_dtype,
        )
        self._action_buf = np.ndarray((1,), dtype=action_dtype)

        state_dtype = np.dtype(
            [
                ("root_rpy_w", float, (3,)),
                ("root_ang_vel_b", float, (3,)),
                ("root_pos_w", float, (3,)),
                ("root_lin_vel_w", float, (3,)),
                ("joint_pos", float, (self.robot.num_joints,)),
                ("joint_vel", float, (self.robot.num_joints,)),
                ("feedback_torque", float, (self.robot.num_joints,)),
            ]
        )
        self.synced_state = SyncedArray(
            "state",
            shape=(1,),
            dtype=state_dtype
        )
        self._state_buf = np.zeros((1,), dtype=state_dtype)

        command_dtype = np.dtype(
            [
                ("vx", float),
                ("vy", float),
                ("vyaw", float),
            ]
        )
        self.synced_command = SyncedArray(
            "command",
            shape=(1,),
            dtype=command_dtype,
        )

        # The last gaze angles (rad) and their time.monotonic(); time 0: none yet.
        gaze_dtype = np.dtype([("yaw", float), ("pitch", float), ("time", float)])
        self.synced_gaze = SyncedArray("gaze", shape=(1,), dtype=gaze_dtype)
        self.synced_gaze.write(np.zeros((1,), dtype=gaze_dtype))
        # The last requested body velocity (m/s, m/s, rad/s), the same way.
        action_vel_dtype = np.dtype([("vx", float), ("vy", float), ("wz", float), ("time", float)])
        self.synced_action_vel = SyncedArray("action_vel", shape=(1,), dtype=action_vel_dtype)
        self.synced_action_vel.write(np.zeros((1,), dtype=action_vel_dtype))
        # The tracked ball: x ahead, y left (m), velocity vx/vy (m/s), std (m), s since seen; time 0: no ball.
        ball_dtype = np.dtype([(k, float) for k in ("x", "y", "vx", "vy", "std", "unseen", "time")])
        self.synced_ball = SyncedArray("ball", shape=(1,), dtype=ball_dtype)
        self.synced_ball.write(np.zeros((1,), dtype=ball_dtype))
        # The last kick request from /platform/high_level_action: kick_type, direction (rad), speed (m/s), time.
        stack_kick_dtype = np.dtype([
            ("kick_type", int), ("direction", float), ("speed", float), ("time", float),
        ])
        self.synced_stack_kick = SyncedArray("stack_kick", shape=(1,), dtype=stack_kick_dtype)
        self.synced_stack_kick.write(np.zeros((1,), dtype=stack_kick_dtype))

    def _init_metrics(self):
        # initialize cross-process synced metrics
        max_events = self.cfg.booster.metrics_max_events
        self.metrics = {
            "low_state_handler": SyncedMetrics(
                "low_state_handler", max_events=max_events
            ),
            "policy_step": SyncedMetrics(
                "policy_step", max_events=max_events
            ),
        }

    def _init_communication(self) -> None:
        try:
            self.create_low_cmd_publisher("booster_deploy_low_cmd_pub")
            self._start_low_state_subscription()
        except Exception as e:
            self.logger.error(f"Failed to initialize communication: {e}")
            raise

    def _start_low_state_subscription(self) -> None:
        """Start ROS 2 subscription loop on a dedicated thread.

        The subscription is run on a dedicated thread and spins a
        SingleThreadedExecutor for the `/low_state` topic, and for the gaze,
        action, ball and safety topics if the task has them.
        """
        gaze_type = action_type = ball_type = estop_type = safety_type = None
        if self.cfg.booster.gaze_topic is not None:
            # Imported here, before Custom mode: a missing workspace fails at start-up.
            from platform_interfaces.msg import GazeTarget as gaze_type
        if self.cfg.booster.action_topic is not None:
            from platform_interfaces.msg import HighLevelAction as action_type
        if self.cfg.booster.ball_topic is not None:
            from std_msgs.msg import String as ball_type
        if self.cfg.booster.estop_topic is not None:
            from std_msgs.msg import Bool as estop_type
        if self.cfg.booster.safety_status_topic is not None:
            from diagnostic_msgs.msg import DiagnosticArray as safety_type

        def low_state_service_executor():
            self.logger.info("Low state subscription started")
            low_state_node = rclpy.create_node("booster_deploy_low_state_sub")
            low_state_node.create_subscription(
                LowState,
                "/low_state",
                self._low_state_handler,
                QoSProfile(
                    depth=1,
                    reliability=ReliabilityPolicy.BEST_EFFORT,
                    history=HistoryPolicy.KEEP_LAST,
                ),
            )
            best_effort = dict(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            b = self.cfg.booster
            for msg_type, topic, handler, qos in (
                (gaze_type, b.gaze_topic, self._gaze_handler, best_effort),
                # A kick request is in one message only: none may be lost or replaced.
                (action_type, b.action_topic, self._action_handler,
                 dict(depth=5, reliability=ReliabilityPolicy.RELIABLE)),
                (ball_type, b.ball_topic, self._ball_handler, best_effort),
                # Latched: a stop from before this start must arrive too.
                (estop_type, b.estop_topic, self._estop_handler,
                 dict(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL)),
                (safety_type, b.safety_status_topic, self._safety_status_handler, best_effort),
            ):
                if msg_type is None:
                    continue
                low_state_node.create_subscription(
                    msg_type,
                    topic,
                    handler,
                    QoSProfile(history=HistoryPolicy.KEEP_LAST, **qos),
                )

            executor = SingleThreadedExecutor()
            executor.add_node(low_state_node)

            try:
                # loop: check exit_event and rclpy.ok()
                while rclpy.ok() and not self.exit_event.is_set():
                    executor.spin_once(timeout_sec=0.1)
            except ExternalShutdownException:
                pass
            except Exception as exc:
                # Suppress RCLError if we are shutting down
                is_rcl_error = "RCLError" in type(exc).__name__
                is_shutting_down = self.exit_event.is_set() or not rclpy.ok()

                if is_rcl_error and is_shutting_down:
                    pass
                else:
                    self.logger.error(
                        "Low state subscription executor stopped: %s",
                        exc,
                        exc_info=True
                    )
            finally:
                executor.shutdown()
                low_state_node.destroy_node()
            self.logger.info("Low state subscription stopped")

        self.low_state_thread = threading.Thread(
            target=low_state_service_executor,
            name="low_state_executor",
            daemon=True,
        )
        self.low_state_thread.start()

    def _low_state_handler(self, low_state_msg: LowState):
        self.metrics["low_state_handler"].mark()
        try:
            if not self.is_running or self.exit_event.is_set():
                return

            # collect state data
            rpy = np.array(low_state_msg.imu_state.rpy, dtype=np.float32)
            gyro = np.array(low_state_msg.imu_state.gyro, dtype=np.float32)
            dof_pos = np.zeros(self.robot.num_joints, dtype=np.float32)
            dof_vel = np.zeros(self.robot.num_joints, dtype=np.float32)
            fb_torque = np.zeros(self.robot.num_joints, dtype=np.float32)

            for i, motor in enumerate(low_state_msg.motor_state_serial):
                dof_pos[i] = motor.q
                dof_vel[i] = motor.dq
                fb_torque[i] = motor.tau_est

            self._check_motors(low_state_msg.motor_state_parallel)
            if not all(np.isfinite(v).all() for v in (rpy, gyro, dof_pos, dof_vel)):
                # One is skipped: damping would drop her. If it goes on, low_state_timeout_s ends the run.
                self._bad_states += 1
                if self._bad_states == 1:
                    self.logger.error("/low_state is not finite; not used")
                return
            self._bad_states = 0

            self._state_buf[0]["root_rpy_w"][:] = rpy
            self._state_buf[0]["root_ang_vel_b"][:] = gyro
            self._state_buf[0]["root_pos_w"][:] = np.zeros(
                3, dtype=np.float32
            )
            self._state_buf[0]["root_lin_vel_w"][:] = np.zeros(
                3, dtype=np.float32
            )
            self._state_buf[0]["joint_pos"][:] = dof_pos
            self._state_buf[0]["joint_vel"][:] = dof_vel
            self._state_buf[0]["feedback_torque"][:] = fb_torque
            self.synced_state.write(self._state_buf)
            now = time.monotonic()
            if self._low_state_time.value > 0.0:
                self._low_state_gap.value = max(self._low_state_gap.value, now - self._low_state_time.value)
            self._low_state_time.value = now
            self.low_state_received_event.set()

            # update velocity commands to synced_command
            cmd = np.zeros((1,), dtype=self.synced_command.dtype)
            cmd[0]["vx"] = self.remoteControlService.get_vx_cmd()
            cmd[0]["vy"] = self.remoteControlService.get_vy_cmd()
            cmd[0]["vyaw"] = self.remoteControlService.get_vyaw_cmd()
            self.synced_command.write(cmd)

        except Exception as e:
            self.is_running = False
            self.safety_abort(f"error in _low_state_handler: {e}")

    def _gaze_handler(self, msg) -> None:
        """Keep the last head angles. A bad message is dropped, never fatal: the head then holds."""
        if msg.mode != msg.MODE_ANGLES:
            return
        yaw, pitch = float(msg.gaze_yaw_rad), float(msg.gaze_pitch_rad)
        if not (math.isfinite(yaw) and math.isfinite(pitch)):
            return
        gaze = np.zeros((1,), dtype=self.synced_gaze.dtype)
        gaze[0] = (yaw, pitch, time.monotonic())
        self.synced_gaze.write(gaze)

    def _action_handler(self, msg) -> None:
        """Keep the last requested velocity; an invalid one counts as a request to stand."""
        vel = [float(msg.vx), float(msg.vy), float(msg.wz)]
        if not msg.velocity_valid or not all(math.isfinite(v) for v in vel):
            vel = [0.0, 0.0, 0.0]
        out = np.zeros((1,), dtype=self.synced_action_vel.dtype)
        out[0] = (*vel, time.monotonic())
        self.synced_action_vel.write(out)
        if msg.kick_type != msg.KICK_NONE:
            now = time.monotonic()
            self._stack_kick_time.value = now
            synced_kick = getattr(self, "synced_stack_kick", None)
            if synced_kick is not None:
                direction = float(getattr(msg, "kick_direction_rad", 0.0))
                speed = float(getattr(msg, "kick_ball_speed_m_s", 0.0))
                if not math.isfinite(direction):
                    direction = 0.0
                if not math.isfinite(speed) or speed < 0.0:
                    speed = 0.0
                req = np.zeros((1,), dtype=synced_kick.dtype)
                req[0] = (int(msg.kick_type), direction, speed, now)
                synced_kick.write(req)

    def _estop_handler(self, msg) -> None:
        self._estop.value = int(bool(msg.data))

    def _safety_status_handler(self, msg) -> None:
        # Only a healthy report counts: a separate process sends these, and goes on with an
        # error after the safety node died. rclpy gives the level as bytes.
        for s in msg.status:
            level = s.level if isinstance(s.level, int) else int.from_bytes(s.level, "little")
            if s.name == "humanoid_safety/supervisor" and level == 0:
                self._safety_time.value = time.monotonic()

    def _ball_handler(self, msg) -> None:
        """Keep the tracked ball; anything else (lost, no transform, bad JSON) means no ball."""
        out = np.zeros((1,), dtype=self.synced_ball.dtype)
        try:
            world = json.loads(msg.data)["world_model"]
            if world["status"] in ("tracking", "coasting"):
                pos = world["position_robot"]
                ball = [float(v) for v in (*pos, world["position_std_m"], world["since_seen_s"])]
                if len(ball) == 4 and all(math.isfinite(v) for v in ball):
                    vx, vy = 0.0, 0.0
                    vel = world.get("velocity_robot")
                    if isinstance(vel, (list, tuple)) and len(vel) == 2:
                        try:
                            cand_vx, cand_vy = float(vel[0]), float(vel[1])
                            if math.isfinite(cand_vx) and math.isfinite(cand_vy):
                                vx, vy = cand_vx, cand_vy
                        except (TypeError, ValueError):
                            pass
                    out[0]["x"], out[0]["y"] = ball[0], ball[1]
                    out[0]["std"], out[0]["unseen"], out[0]["time"] = ball[2], ball[3], time.monotonic()
                    names = out.dtype.names or ()
                    if "vx" in names and "vy" in names:
                        out[0]["vx"], out[0]["vy"] = vx, vy
        except (KeyError, TypeError, ValueError):
            pass
        self.synced_ball.write(out)

    def create_low_cmd_publisher(self, name):
        self.publish_node = rclpy.create_node(name)
        publisher = self.publish_node.create_publisher(
            LowCmd,
            "joint_ctrl",
            QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST
            )
        )
        self.low_cmd_publisher = publisher

        # construct low_cmd struct
        self.low_cmd = LowCmd()  # type: ignore
        self.low_cmd.cmd_type = LowCmd.CMD_TYPE_SERIAL   # type: ignore
        motor_cmd_buf = [
            MotorCmd() for _ in range(self.robot.num_joints)
        ]  # type: ignore
        for i in range(self.robot.num_joints):
            motor_cmd_buf[i].q = 0.0
            motor_cmd_buf[i].dq = 0.0
            motor_cmd_buf[i].tau = 0.0
            motor_cmd_buf[i].kp = 0.0
            motor_cmd_buf[i].kd = 0.0
            motor_cmd_buf[i].weight = 0.0
        self.low_cmd.motor_cmd.extend(motor_cmd_buf)
        self.motor_cmd = self.low_cmd.motor_cmd

        self.rpc_service_client = self.publish_node.create_client(
            RpcService, "booster_rpc_service"
        )

        return publisher

    def _call_booster_rpc(
        self,
        api_id: int,
        body: dict[str, object] | None = None,
    ) -> tuple[bool, dict | None]:
        """Call Booster's ROS2 Loco RPC and parse its JSON response."""
        if self.rpc_service_client is None:
            self.logger.error("booster_rpc_service client is not initialized")
            return False, None

        try:
            request = RpcService.Request()
            request.msg = BoosterApiReqMsg()
            request.msg.api_id = api_id
            request.msg.body = json.dumps(body) if body is not None else ""

            future = self.rpc_service_client.call_async(request)
            rclpy.spin_until_future_complete(
                self.publish_node, future, timeout_sec=_RPC_TIMEOUT_S)
            if not future.done():  # never wait forever: this call also enters damping
                self.rpc_service_client.remove_pending_request(future)
                self.logger.error("booster_rpc_service timed out (api %s)", api_id)
                return False, None
            result = future.result()
        except Exception as exc:
            self.logger.error("booster_rpc_service call failed: %s", exc)
            return False, None

        if result is None:
            self.logger.error("booster_rpc_service returned no result")
            return False, None

        parsed = None
        if result.msg.body:
            try:
                parsed = json.loads(result.msg.body)
            except json.JSONDecodeError:
                self.logger.warning(
                    "booster_rpc_service returned non-JSON body: %s",
                    result.msg.body,
                )

        if result.msg.status != 0:
            self.logger.warning(
                "booster_rpc_service status=%s body=%s",
                result.msg.status,
                result.msg.body,
            )
            return False, parsed
        return True, parsed

    def _change_robot_mode(self, mode_name: str) -> bool:
        mode_values = {
            "damping": _RobotModeInt.kDamping,
            "prepare": _RobotModeInt.kPrepare,
            "walking": _RobotModeInt.kWalking,
            "walk": _RobotModeInt.kWalking,
            "custom": _RobotModeInt.kCustom,
        }
        normalized = mode_name.strip().lower()
        if normalized not in mode_values:
            raise ValueError(
                f"Unsupported robot mode {mode_name!r}; "
                "expected 'damping', 'prepare', 'walking' (or 'walk'), or 'custom'"
            )

        if not self.rpc_service_client.wait_for_service(timeout_sec=15.0):
            self.logger.error("booster_rpc_service is unavailable")
            return False

        expected_mode = mode_values[normalized]
        display_name = (
            "Walking" if expected_mode == _RobotModeInt.kWalking
            else normalized.capitalize()
        )
        for _ in range(20):
            ok, _ = self._call_booster_rpc(
                _LOC_API_CHANGE_MODE,
                {"mode": expected_mode},
            )
            if ok:
                status_ok, status = self._call_booster_rpc(
                    _LOC_API_GET_STATUS
                )
                if (
                    status_ok
                    and status is not None
                    and int(status.get("current_mode", -1)) == expected_mode
                ):
                    self.logger.info("Robot switched to %s mode", display_name)
                    return True
            time.sleep(0.5)

        self.logger.error("Failed to switch robot to %s mode", display_name)
        return False

    def _exit_mode_from_posture(self) -> str:
        """exit_mode "auto": "prepare" for an upright robot, "damping" if lying, falling or unknown."""
        age = self.low_state_age()
        if not age <= _UPRIGHT_STATE_AGE_S:
            self.logger.warning("Exit: no fresh /low_state, posture unknown -> damping")
            return "damping"
        state = self.synced_state.read()[0]
        roll, pitch = (float(v) for v in state["root_rpy_w"][:2])
        tilt = math.acos(min(max(math.cos(roll) * math.cos(pitch), -1.0), 1.0))
        rate = math.hypot(*(float(v) for v in state["root_ang_vel_b"][:2]))
        # Written so that a NaN fails it.
        upright = tilt <= _UPRIGHT_TILT_RAD and rate <= _UPRIGHT_RATE_RAD_S
        mode = "prepare" if upright else "damping"
        self.logger.info("Exit: trunk tilt %.0f deg, roll/pitch rate %.1f rad/s -> %s",
                         math.degrees(tilt), rate, mode)
        return mode

    def _prime_custom_command(self) -> None:
        """Preload the PVT-style PD hold command before leaving PVT."""
        state = self.synced_state.read()[0]
        joint_pos = state["joint_pos"]
        prepare_state = self.robot.cfg.prepare_state
        for i in range(self.robot.num_joints):
            self.motor_cmd[i].q = float(joint_pos[i])
            self.motor_cmd[i].kp = float(prepare_state.stiffness[i])
            self.motor_cmd[i].kd = float(prepare_state.damping[i])
            self.motor_cmd[i].tau = 0.0
        # The low-level controller keeps this command when Custom is entered,
        # until the locomotion policy publishes its first action.
        self.low_cmd_publisher.publish(self.low_cmd)

    def start_custom_mode_conditionally(self):
        print(f"{self.remoteControlService.get_custom_mode_operation_hint()}")
        while not self.exit_event.is_set():
            if self.remoteControlService.start_custom_mode():
                break
            time.sleep(0.1)

        if self.exit_event.is_set():
            return False

        while (
            rclpy.ok()
            and not self.exit_event.is_set()
            and not self.low_state_received_event.wait(timeout=0.5)
        ):
            self.logger.info("Waiting for first '/low_state' message")

        if not self.low_state_received_event.is_set():
            self.logger.error("No valid '/low_state'; refusing Custom mode")
            return False

        # Python-side walking preparation is allowed only from an upright
        # posture.  This is a single check at the X trigger; interpolation
        # itself intentionally has no additional posture checks.
        if self.cfg.robot.prepare_mode.strip().lower() == "walking":
            state = self.synced_state.read()[0]
            rpy = torch.from_numpy(state["root_rpy_w"]).to(dtype=torch.float32)
            projected_gravity = lab_math.quat_apply_inverse(
                lab_math.quat_from_euler_xyz(*rpy).squeeze(),
                torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32),
            )
            if projected_gravity[2] > -0.5:
                self.logger.error(
                    "Refusing walk preparation: robot posture is unsafe "
                    "(projected_gravity[2]=%.3f). Switching to damping mode.",
                    float(projected_gravity[2]),
                )
                self.safety_abort_event.set()
                self._change_robot_mode("damping")
                return False

            while rclpy.ok() and self.low_cmd_publisher.get_subscription_count() == 0:
                self.logger.info("Waiting for '/joint_ctrl' subscriber, retry in 0.5s")
                time.sleep(0.5)

            # Match standing preparation's hold position and PVT-style PD
            # gains.  Locomotion takes over only after Custom is entered.
            # Send exactly one command while PVT still owns the robot; the
            # low-level controller retains it across the Custom transition.
            self._prime_custom_command()
            # Give the low-level/PVT path time to receive and retain the
            # non-zero-gain hold command before relinquishing control.
            time.sleep(0.1)

            # The Python locomotion policy publishes joint_ctrl commands.  The
            # robot must be in Custom mode for those commands to be accepted;
            # merely starting the inference process leaves a robot that was in
            # PVT mode under the previous controller.
            if not self._change_robot_mode("custom"):
                self.logger.error(
                    "Failed to switch to Custom mode for walking preparation"
                )
                return False

            # Walking preparation uses the Python locomotion policy directly;
            # do not run the PVT interpolation.
            self.logger.info(
                "Walking preparation accepted; starting zero-command locomotion"
            )
            return True

        while rclpy.ok() and self.low_cmd_publisher.get_subscription_count() == 0:
            self.logger.info("Waiting for '/joint_ctrl' subscriber, retry in 0.5s")
            time.sleep(0.5)

        self.logger.info("Subscriber found, starting control loop")        

        prepare_state = self.robot.cfg.prepare_state
        init_joint_pos = self.synced_state.read()[0]['joint_pos']
        for i in range(self.robot.num_joints):
            self.motor_cmd[i].q = init_joint_pos[i]
            self.motor_cmd[i].kp = float(prepare_state.stiffness[i])
            self.motor_cmd[i].kd = float(prepare_state.damping[i])

        self.low_cmd_publisher.publish(self.low_cmd)
        time.sleep(0.1)

        if not self._change_robot_mode("custom"):
            self.logger.error("Failed to switch to Custom mode")
            return False

        trans = np.linspace(init_joint_pos, prepare_state.joint_pos, num=500)
        start_time = time.perf_counter()
        for i in range(500):
            for j in range(self.robot.num_joints):
                self.motor_cmd[j].q = trans[i][j]
            self.low_cmd_publisher.publish(self.low_cmd)
            while time.perf_counter() < start_time + (i + 1) * 0.002:
                time.sleep(0.0002)
        if self.cfg.robot.prepare_mode.strip().lower() == "walking":
            self.logger.info(
                "Prepare pose reached; starting Python RL walking with zero commands"
            )
        self.logger.info("Custom mode started, initialized with prepare pose")
        return True

    def _build_prepare_cfg(self):
        """Build the matching robot locomotion config for walking preparation."""
        robot_name = self.cfg.robot.name.lower()
        if "t2" in robot_name:
            from tasks.locomotion.robots.t2 import T2WalkTaskCfg
            walk_cfg = T2WalkTaskCfg()
        elif "t1" in robot_name:
            from tasks.locomotion.robots.t1 import T1WalkControllerCfg1
            walk_cfg = T1WalkControllerCfg1()
        elif "k1" in robot_name:
            from tasks.locomotion.robots.k1 import K1WalkTaskCfg
            walk_cfg = K1WalkTaskCfg()
        else:
            raise RuntimeError(f"No locomotion preparation policy for robot {self.cfg.robot.name!r}")
        prepare_cfg = deepcopy(self.cfg)
        # The hand-off command and the prepare controller must use the
        # matching locomotion robot gains, not gains inherited from a task
        # policy that happens to run on the same robot.
        prepare_cfg.robot = deepcopy(walk_cfg.robot)
        prepare_cfg.policy = deepcopy(walk_cfg.policy)
        prepare_cfg.vel_command = deepcopy(walk_cfg.vel_command)
        prepare_cfg.robot.prepare_mode = "walking"
        return prepare_cfg

    def start_rl_gait_conditionally(self, wait_for_trigger: bool = True):
        """Start RL mode and spawn inference process and publisher thread."""
        if wait_for_trigger:
            print(f"{self.remoteControlService.get_rl_gait_operation_hint()}")
            while not self.exit_event.is_set():
                if self.remoteControlService.start_rl_gait():
                    break
                time.sleep(0.1)

        if self.exit_event.is_set():
            return False

        # In walking preparation, start the matching zero-command locomotion
        # policy immediately; the child switches to the task policy after A/r.
        process_cfg = self.cfg
        prepare_then_task = (
            self.cfg.robot.prepare_mode.strip().lower() == "walking"
        )
        if prepare_then_task:
            process_cfg = self._build_prepare_cfg()
        self.inference_process = mp.Process(
            target=BoosterRobotPortal.inference_process_func,
            args=(process_cfg, self, prepare_then_task),
            daemon=True,
        )
        self.inference_process.start()
        self.logger.info("Inference process started")

        # In walking preparation the locomotion policy is command-free, so do
        # not advertise velocity controls until the task policy is enabled.
        if not prepare_then_task and self.cfg.vel_command is not None:
            print(f"{self.remoteControlService.get_operation_hint()}")
        return True

    def cleanup(self) -> None:
        """Clean up resources (idempotent)."""
        if self._cleanup_done:
            return
        self._cleanup_done = True

        self.logger.info("Doing cleanup...")

        # stop threads and processes
        self.is_running = False
        self.exit_event.set()

        # wait for inference process
        if (
            self.inference_process is not None
            and self.inference_process.is_alive()
        ):
            self.logger.info("Waiting for inference process...")
            self.inference_process.join(timeout=2.0)
            if self.inference_process.is_alive():
                self.logger.warning(
                    "Inference process did not stop, terminating...")
                self.inference_process.terminate()
                self.inference_process.join(timeout=1.0)
                if self.inference_process.is_alive():  # it hangs: do not wait for it forever at exit
                    self.inference_process.kill()

        # close communications
        try:
            self.remoteControlService.close()
        except Exception as e:
            self.logger.error(f"Error closing remote control: {e}")

        if self.low_cmd_process is not None and self.low_cmd_process.is_alive():
            self.logger.info("Waiting for low cmd publisher process...")
            self.low_cmd_process.join(timeout=2.0)
            if self.low_cmd_process.is_alive():
                self.logger.warning(
                    "Low cmd publisher process did not stop, terminating...")
                self.low_cmd_process.terminate()
                self.low_cmd_process.join(timeout=1.0)

        try:
            thread = self.low_state_thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)

        except Exception as e:
            self.logger.error(f"Error waiting for low state thread: {e}")

        if rclpy.ok():
            rclpy.shutdown()

        self.logger.info("Cleanup complete")

        print(f"Longest wait of the run: /low_state {self._low_state_gap.value:.3f} s, "
              f"policy step {self._step_gap.value:.3f} s")
        # Print synced metrics summary to stdout
        for name, metric in self.metrics.items():
            stats = metric.compute()
            print(
                f"METRICS {name}: count={stats['count']}, "
                f"freq={stats['freq_hz']:.3f}Hz, "
                f"mean_period={stats['mean_period_s']}, "
                f"min={stats['min_period_s']}, max={stats['max_period_s']}"
            )

    def run(self):
        """Main loop: monitor inference process and diagnostics (10Hz)."""

        print("Initialization complete.")

        prepare_mode = self.cfg.robot.prepare_mode.strip().lower()
        if prepare_mode not in ("walking", "standing"):
            raise ValueError(
                f"Unsupported prepare_mode {self.cfg.robot.prepare_mode!r}; "
                "expected 'walking' or 'standing'"
            )

        # Walking preparation starts the Python locomotion policy immediately
        # with zero commands; A/r then unlocks its velocity input.  Other
        # policies, and standing preparation, wait for A/r before inference.
        if not self.start_custom_mode_conditionally():
            print("Custom mode initialization cancelled.")
        elif not self.start_rl_gait_conditionally(
            wait_for_trigger=prepare_mode == "standing"
        ):
            print("RL mode initialization cancelled.")
        else:
            if prepare_mode == "walking":
                print(f"{self.remoteControlService.get_rl_gait_operation_hint()}")
            # main loop: wait for exit signal
            while self.is_running and not self.exit_event.is_set():
                if (
                    prepare_mode == "walking"
                    and not self.task_start_event.is_set()
                    and self.remoteControlService.start_rl_gait()
                ):
                    self.task_start_event.set()
                    self.velocity_commands_enabled_event.set()
                    self.logger.info("Task policy enabled after A trigger")
                    if self.cfg.vel_command is not None:
                        print(f"{self.remoteControlService.get_operation_hint()}")
                # The remote service lives in this process; the task policy in
                # the inference process. Forward kicks only once the task runs.
                if self.remoteControlService.kick_requested() and (
                    prepare_mode != "walking" or self.task_start_event.is_set()
                ):
                    self.kick_request_event.set()
                # check whether the inference process is alive
                if self.inference_process is not None:
                    inference_process_alive = self.inference_process.is_alive()
                    if not inference_process_alive:
                        self.is_running = False
                        if not self.exit_event.is_set():  # a normal end sets it first
                            self.safety_abort("inference process died unexpectedly")
                        break
                age = self.step_age()
                if age > self.cfg.booster.step_timeout_s and not self.exit_event.is_set():
                    self.is_running = False
                    self.safety_abort(f"the policy process sent no command for {age:.2f} s")
                    break
                time.sleep(0.1)

        exit_mode = "damping" if self.safety_abort_event.is_set() else self.cfg.booster.exit_mode.strip().lower()
        by_posture = exit_mode == "auto"
        if by_posture:
            exit_mode = self._exit_mode_from_posture()
        exit_mode_display = "Walking" if exit_mode == "walk" else exit_mode.capitalize()
        self.logger.info(
            "Custom mode ended; explicitly switching to %s mode...",
            exit_mode_display,
        )
        try:
            if not self._change_robot_mode(exit_mode):
                self.logger.error(
                    "Custom mode ended, but switching to %s mode failed",
                    exit_mode_display,
                )
                if by_posture and exit_mode != "damping":  # never leave her in Custom
                    self._change_robot_mode("damping")
        except ValueError as exc:
            self.logger.error("Custom mode exit configuration is invalid: %s", exc)

    def __enter__(self) -> BoosterRobotPortal:
        return self

    def __exit__(self, *args) -> None:
        self.cleanup()

    @staticmethod
    def inference_process_func(
        cfg: ControllerCfg,
        portal: BoosterRobotPortal,
        prepare_then_task: bool = False,
    ) -> None:
        controller = BoosterRobotController(cfg, portal)
        controller.run(stop_event=portal.task_start_event if prepare_then_task else None)
        if prepare_then_task and not portal.exit_event.is_set():
            BoosterRobotController(portal.cfg, portal).run()
        portal.logger.info("Inference process stopped.")


class BoosterRobotController(BaseController):
    '''Controller for Booster robots. Note that this controller runs in a
    separate process forked by BoosterRobotPortal.
    '''
    def __init__(self, cfg: ControllerCfg, portal: BoosterRobotPortal) -> None:
        super().__init__(cfg)
        self.portal = portal
        # Walking preparation starts inference before A/r, but keeps velocity
        # commands masked until that trigger is received.
        self._velocity_commands_enabled = not (
            cfg.robot.prepare_mode.strip().lower() == "walking"
            and cfg.vel_command is not None
        )

    def kick_requested(self) -> bool:
        """A kick was asked for since the last call (forwarded by the portal)."""
        event = self.portal.kick_request_event
        if event.is_set():
            event.clear()
            return True
        return False

    def gaze_target(self) -> tuple[float, float, float] | None:
        """The last gaze (yaw, pitch in rad, age in s), or None before the first one."""
        gaze = self.portal.synced_gaze.read()[0]
        if gaze["time"] == 0.0:
            return None
        return float(gaze["yaw"]), float(gaze["pitch"]), time.monotonic() - float(gaze["time"])

    def action_velocity(self) -> tuple[float, float, float, float] | None:
        """The last requested (vx, vy, wz, age in s), or None before the first one."""
        vel = self.portal.synced_action_vel.read()[0]
        if vel["time"] == 0.0:
            return None
        return (float(vel["vx"]), float(vel["vy"]), float(vel["wz"]),
                time.monotonic() - float(vel["time"]))

    def stack_stop(self) -> tuple[str, bool]:
        """Why the soccer stack may not move the robot ("" if it may), and whether that is its
        emergency stop, which stops the remote's sticks too."""
        cfg, portal = self.cfg.booster, self.portal
        if cfg.estop_topic is None:
            return "", False
        if portal._estop.value == 1:
            return "emergency stop", True
        if portal._estop.value != 0:
            return "no emergency-stop signal yet", False
        if (cfg.safety_status_topic is not None
                and time.monotonic() - portal._safety_time.value > cfg.safety_status_timeout_s):
            return "the safety node is silent or unhealthy", False
        if portal._hot_joint.value >= 0:
            return f"motor {portal._hot_joint.value} is too hot ({portal._hot_temp.value} C), sit her down", False
        if portal.low_state_age() > cfg.low_state_pause_s:
            return f"no /low_state for {portal.low_state_age():.2f} s", False
        return "", False

    def stack_kick(self) -> bool:
        """The soccer stack asked for a kick since the last call, at most 0.5 s ago."""
        asked = self.portal._stack_kick_time.value
        self.portal._stack_kick_time.value = 0.0
        return asked > 0.0 and time.monotonic() - asked < 0.5

    def stack_kick_request(self) -> tuple[int, float, float] | None:
        """Consume a fresh stack kick request as (kick_type, direction_rad, target_speed_m_s), or None."""
        if not self.stack_kick():
            return None
        synced_kick = getattr(self.portal, "synced_stack_kick", None)
        if synced_kick is None:
            return (1, 0.0, 0.0)
        req = synced_kick.read()[0]
        if float(req["time"]) == 0.0:
            return (1, 0.0, 0.0)
        return int(req["kick_type"]), float(req["direction"]), float(req["speed"])

    def tracked_ball(self) -> tuple[float, float, float, float] | None:
        """The ball as (x ahead, y left, std in m, s since it was last seen), or None."""
        ball = self.portal.synced_ball.read()[0]
        age = time.monotonic() - float(ball["time"])
        if ball["time"] == 0.0 or age > 0.5:
            return None
        return float(ball["x"]), float(ball["y"]), float(ball["std"]), float(ball["unseen"]) + age

    def tracked_ball_velocity(self) -> tuple[float, float]:
        """The tracked ball's velocity (vx ahead, vy left in m/s) in the robot frame, or (0, 0)."""
        ball = self.portal.synced_ball.read()[0]
        age = time.monotonic() - float(ball["time"])
        names = ball.dtype.names or ()
        if ball["time"] == 0.0 or age > 0.5 or "vx" not in names or "vy" not in names:
            return (0.0, 0.0)
        return float(ball["vx"]), float(ball["vy"])

    def update_vel_command(self):
        if not self._velocity_commands_enabled:
            self.vel_command.lin_vel_x = 0.0
            self.vel_command.lin_vel_y = 0.0
            self.vel_command.ang_vel_yaw = 0.0
            return
        cmd = self.portal.synced_command.read()[0]

        # Already in m/s and rad/s (JoystickConfig scales the stick): clip, do not scale again.
        self.vel_command.set_clamped(cmd["vx"], cmd["vy"], cmd["vyaw"])

    def update_state(self) -> None:
        state = self.portal.synced_state.read()[0]

        self.robot.data.joint_pos = torch.from_numpy(
            state["joint_pos"]).to(dtype=torch.float32).to(
                self.robot.data.device)
        self.robot.data.joint_vel = torch.from_numpy(
            state["joint_vel"]).to(dtype=torch.float32).to(
                self.robot.data.device)
        self.robot.data.feedback_torque = torch.from_numpy(
            state["feedback_torque"]).to(dtype=torch.float32).to(
                self.robot.data.device)
        self.robot.data.root_pos_w = torch.from_numpy(
            state["root_pos_w"]).to(dtype=torch.float32).to(
                self.robot.data.device)
        rpy_t = torch.from_numpy(state["root_rpy_w"]).to(
            dtype=torch.float32).to(self.robot.data.device)
        self.robot.data.root_quat_w = lab_math.quat_from_euler_xyz(
            *rpy_t
        ).squeeze()
        self.robot.data.root_lin_vel_b = lab_math.quat_apply_inverse(
            self.robot.data.root_quat_w,
            torch.from_numpy(
                state["root_lin_vel_w"]).to(dtype=torch.float32).to(
                    self.robot.data.device)
        )
        self.robot.data.root_ang_vel_b = torch.from_numpy(
            state["root_ang_vel_b"]).to(dtype=torch.float32).to(
                self.robot.data.device)

    def ctrl_step(self, dof_targets: torch.Tensor) -> None:
        if not all(bool(torch.isfinite(v).all()) for v in (
                dof_targets, self.robot.joint_stiffness, self.robot.joint_damping)):
            super().stop()
            self.portal.safety_abort("the policy's command is not finite; not sent")
            return
        for i in range(self.robot.num_joints):
            self.portal.motor_cmd[i].q = float(dof_targets[i].item())
            kp_val = float(self.robot.joint_stiffness[i].item())
            kd_val = float(self.robot.joint_damping[i].item())
            self.portal.motor_cmd[i].kp = kp_val
            self.portal.motor_cmd[i].kd = kd_val
        self.portal.low_cmd_publisher.publish(self.portal.low_cmd)

    def stop(self):
        super().stop()
        self.portal.exit_event.set()

    def safety_stop(self):
        super().stop()
        self.portal.safety_abort("the policy asked for a safety stop")

    def run(self, stop_event=None):
        self.update_state()
        if self.vel_command is not None:
            self.update_vel_command()
        self.start()
        next_inference_time = time.perf_counter()
        while (
            self.is_running
            and not self.portal.exit_event.is_set()
            and not (stop_event is not None and stop_event.is_set())
        ):
            if (
                not self._velocity_commands_enabled
                and self.portal.velocity_commands_enabled_event.is_set()
            ):
                self._velocity_commands_enabled = True
            if time.perf_counter() < next_inference_time:
                time.sleep(0.0002)
                continue
            next_inference_time += self.cfg.policy_dt

            age = self.portal.low_state_age()
            if age > self.cfg.booster.low_state_timeout_s:
                self.is_running = False
                self.portal.safety_abort(f"no /low_state for {age:.2f} s")
                break
            self.update_state()
            if self.vel_command is not None:
                self.update_vel_command()
            self.portal.metrics["policy_step"].mark()
            dof_targets = self.policy_step()
            self.ctrl_step(dof_targets)
            now, last = time.monotonic(), self.portal._step_time.value
            if last > 0.0:
                self.portal._step_gap.value = max(self.portal._step_gap.value, now - last)
            self.portal._step_time.value = now

        self.portal._step_time.value = 0.0  # the next policy may take longer to load
        if stop_event is None:
            self.portal.exit_event.set()
