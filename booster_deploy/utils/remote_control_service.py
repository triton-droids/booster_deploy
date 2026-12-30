from typing import Optional
import evdev
import threading
import dataclasses
from dataclasses import dataclass
import time
import termios
import tty
import select
import atexit
import sys

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from booster_interface.msg import RemoteControllerState

# RemoteControllerState.event values (SDL2) for a pad that went away:
# SDL_JOYDEVICEREMOVED, SDL_CONTROLLERDEVICEREMOVED.
_SDL_REMOVED = (0x606, 0x654)


@dataclass
class JoystickConfig:
    max_vx: float = 1.
    max_vy: float = 1.
    max_vyaw: float = 1.
    control_threshold: float = 0.1
    # logitech
    custom_mode_button: evdev.ecodes = evdev.ecodes.BTN_X
    rl_gait_button: evdev.ecodes = evdev.ecodes.BTN_A
    kick_button: evdev.ecodes = evdev.ecodes.BTN_Y  # tasks with a kick (k1_bhuman_kick)
    estop_button: evdev.ecodes = evdev.ecodes.BTN_B  # the operator's emergency stop: damping
    x_axis: evdev.ecodes = evdev.ecodes.ABS_Y
    y_axis: evdev.ecodes = evdev.ecodes.ABS_X
    yaw_axis: evdev.ecodes = evdev.ecodes.ABS_Z

    # xiaoji (use the same X=Custom, A=RL mode mapping)
    # x_axis: evdev.ecodes = evdev.ecodes.ABS_Y
    # y_axis: evdev.ecodes = evdev.ecodes.ABS_X
    # yaw_axis: evdev.ecodes = evdev.ecodes.ABS_RX


def pick_yaw_axis(axes, configured: int) -> int:
    """The axis to turn with on this device.

    ``ABS_Z`` is the right stick's x on DirectInput pads (Logitech in D mode),
    but the *left trigger* on XInput pads (Xbox, Logitech in X mode, which
    have the right stick on ``ABS_RX``). A trigger rests at the bottom of its
    range, which ``_scale`` maps to full negative, so turning on ``ABS_Z`` with
    an Xbox pad commanded a full-speed turn after any LT press (LT+Back,
    LT+Start). So: if the device has ``ABS_RX``, turn with it.
    """
    if configured == evdev.ecodes.ABS_Z and evdev.ecodes.ABS_RX in axes:
        return evdev.ecodes.ABS_RX
    return configured


class RemoteControlService:
    """Service for handling joystick remote control input without display dependencies."""

    def __init__(self, config: Optional[JoystickConfig] = None):
        """Initialize remote control service with optional configuration."""
        self.config = config or JoystickConfig()
        self._lock = threading.Lock()
        self._running = True
        self.vx = 0.0
        self.vy = 0.0
        self.vyaw = 0.0

        self.joystick = None
        self.joystick_runner = None
        self.keyboard_runner = None
        self.ros_node = None
        self.ros_executor = None
        self.ros_runner = None
        self._topic_custom_mode = False
        self._topic_rl_gait = False
        self._topic_had_publisher = False
        self._topic_kick = False
        self._joystick_kick_held = False
        self._topic_estop = False

        self._init_keyboard_control()
        self._start_keyboard_thread()

        try:
            self._init_joystick()
            self._start_joystick_thread()
        except Exception as e:
            print(f"{e}, trying /remote_controller_state topic fallback...")
            try:
                self._init_topic_fallback()
            except Exception as topic_error:
                print(f"{topic_error}, downgrade to keyboard control")

    def get_operation_hint(self) -> str:
        if hasattr(self, "joystick") and getattr(self, "joystick") is not None:
            return "Joystick left axis for forward/backward/left/right, right axis for rotation left/right"
        if self.ros_node is not None:
            return "Remote controller topic or keyboard 'w'/'s'/'a'/'d'/'q'/'e' controls velocity, press 'Space' to stop."
        return "Press keyboard 'w'/'s' to increase/decrease vx; Press 'a'/'d' to increase/decrease vy; Press 'q'/'e' to increase/decrease vyaw, press 'Space' to stop."

    def get_custom_mode_operation_hint(self) -> str:
        if hasattr(self, "joystick") and getattr(self, "joystick") is not None:
            return "Press joystick button X to start custom mode."
        if self.ros_node is not None:
            return "Press remote controller button X or keyboard 'x' to start custom mode."
        return "Press keyboard 'x' to start custom mode."

    def get_rl_gait_operation_hint(self) -> str:
        # Keep the mode-switch prompt consistent across joystick, ROS topic,
        # and keyboard input paths.
        return "Press remote controller button A or keyboard 'r' to start RL mode."

    def _init_keyboard_control(self):
        self.keyboard_start_custom_mode = False
        self.keyboard_start_rl_gait = False
        self.keyboard_kick = False
        self.keyboard_estop = False

    def _start_keyboard_thread(self):
        # Start a thread that reads stdin in cbreak mode and dispatches presses.
        self.keyboard_runner = threading.Thread(target=self._keyboard_listener, daemon=True)
        # Save original terminal attrs so we can restore later
        try:
            if sys.stdin.isatty():
                self._stdin_tty = True
                self._old_termios = termios.tcgetattr(sys.stdin.fileno())
            else:
                self._stdin_tty = False
                self._old_termios = None
        except Exception:
            self._stdin_tty = False
            self._old_termios = None

        # Ensure we attempt to clean up terminal on process exit
        try:
            atexit.register(self.close)
        except Exception:
            pass

        self.keyboard_runner.start()

    def _keyboard_listener(self):
        # Use cbreak mode so we can read key presses without requiring Enter.
        fd = None
        try:
            if not getattr(self, "_stdin_tty", False):
                # stdin is not a tty; nothing to do
                return
            fd = sys.stdin.fileno()
            tty.setcbreak(fd)
            while self._running:
                # small timeout to allow clean shutdown
                rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
                if rlist:
                    ch = sys.stdin.read(1)
                    if ch == "\x03":  # Ctrl-C
                        # Let the main program handle KeyboardInterrupt
                        continue
                    if ch == " ":
                        key = "space"
                    else:
                        key = ch
                    try:
                        self._handle_keyboard_press(key)
                    except Exception:
                        # swallow handler errors to keep listener alive
                        pass
        finally:
            # restore terminal settings if we changed them
            try:
                if fd is not None and getattr(self, "_old_termios", None) is not None:
                    termios.tcsetattr(fd, termios.TCSADRAIN, self._old_termios)
            except Exception:
                pass

    def _handle_keyboard_press(self, key):
        message = None
        with self._lock:
            if key == "x":
                self.keyboard_start_custom_mode = True
            if key == "r":
                self.keyboard_start_rl_gait = True
            if key == "k":
                self.keyboard_kick = True
                message = "KICK requested"
            if key == "z":
                self.keyboard_estop = True
                message = "EMERGENCY STOP: damping"
            if key == "w":
                old_x = self.vx
                self.vx = min(self.vx + 0.1, self.config.max_vx)
                message = f"VX: {old_x:.1f} => {self.vx:.1f}"
            if key == "s":
                old_x = self.vx
                self.vx = max(self.vx - 0.1, -self.config.max_vx)
                message = f"VX: {old_x:.1f} => {self.vx:.1f}"
            if key == "a":
                old_y = self.vy
                self.vy = min(self.vy + 0.1, self.config.max_vy)
                message = f"VY: {old_y:.1f} => {self.vy:.1f}"
            if key == "d":
                old_y = self.vy
                self.vy = max(self.vy - 0.1, -self.config.max_vy)
                message = f"VY: {old_y:.1f} => {self.vy:.1f}"
            if key == "q":
                old_yaw = self.vyaw
                self.vyaw = min(self.vyaw + 0.1, self.config.max_vyaw)
                message = f"VYaw: {old_yaw:.1f} => {self.vyaw:.1f}"
            if key == "e":
                old_yaw = self.vyaw
                self.vyaw = max(self.vyaw - 0.1, -self.config.max_vyaw)
                message = f"VYaw: {old_yaw:.1f} => {self.vyaw:.1f}"
            if key == "space":
                self.vx = 0
                self.vy = 0
                self.vyaw = 0
                message = "FULL STOP"
        if message is not None:
            print(message)

    def _init_topic_fallback(self) -> None:
        """Subscribe to the ROS2 remote-controller state as a fallback input."""
        if not rclpy.ok():
            raise RuntimeError("rclpy is not initialized")

        self.ros_node = rclpy.create_node("remote_control_topic_sub")
        self.ros_executor = SingleThreadedExecutor()

        def topic_callback(msg: RemoteControllerState):
            if msg.event in _SDL_REMOVED:
                self._stop_motion("remote controller disconnected")
                return
            with self._lock:
                self.vx = -float(msg.ly) * self.config.max_vx
                self.vy = -float(msg.lx) * self.config.max_vy
                self.vyaw = -float(msg.rx) * self.config.max_vyaw

                if msg.hat_r:  # right is negative, as for the stick
                    self.vyaw = -self.config.max_vyaw * 0.5
                elif msg.hat_l:
                    self.vyaw = self.config.max_vyaw * 0.5
                if msg.hat_u:
                    self.vx = self.config.max_vx * 0.5
                elif msg.hat_d:
                    self.vx = -self.config.max_vx * 0.5

                # Keep the topic mapping aligned with the physical controller:
                # X starts Custom mode and A starts RL mode. ``getattr`` keeps
                # the callback compatible with older message definitions.
                # Button messages can be followed by an axis update before the
                # controller's 10 Hz polling loop runs. Latch the press until
                # it is consumed so short X/A presses are not missed.
                if getattr(msg, "x", False):
                    self._topic_custom_mode = True
                if getattr(msg, "a", False):
                    self._topic_rl_gait = True
                if getattr(msg, "y", False):
                    self._topic_kick = True
                if getattr(msg, "b", False):
                    self._topic_estop = True

        self.ros_node.create_subscription(
            RemoteControllerState,
            "/remote_controller_state",
            topic_callback,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.ros_executor.add_node(self.ros_node)

        def ros_spinner():
            while self._running and rclpy.ok():
                self.ros_executor.spin_once(timeout_sec=0.1)
                self._check_topic_publisher()

        self.ros_runner = threading.Thread(target=ros_spinner, daemon=True)
        self.ros_runner.start()
        print("Subscribed to /remote_controller_state topic as fallback")

    def _stop_motion(self, reason: str) -> None:
        """Zero the velocity command: its source is gone, the last value must not stay."""
        with self._lock:
            moving = bool(self.vx or self.vy or self.vyaw)
            self.vx = self.vy = self.vyaw = 0.0
        if moving:
            print(f"Velocity command set to zero: {reason}")

    def _check_topic_publisher(self) -> None:
        """Stop when /remote_controller_state loses its last publisher. The topic is
        event-driven (a stick held still sends nothing), so silence alone is not a loss."""
        present = self.ros_node.count_publishers("/remote_controller_state") > 0
        if self._topic_had_publisher and not present:
            self._stop_motion("/remote_controller_state has no publisher")
        self._topic_had_publisher = present

    def _joystick_pressed(self, button: int) -> bool:
        """An unplugged pad raises OSError: not pressed, and no crash in Custom mode."""
        try:
            return self.joystick is not None and button in self.joystick.active_keys()
        except OSError:
            return False

    def _init_joystick(self) -> None:
        """Initialize and validate joystick connection using evdev."""
        try:
            devices = [evdev.InputDevice(path) for path in evdev.list_devices()]
            joystick = None

            for device in devices:
                caps = device.capabilities()
                # print(f"Device {device.name}:")
                # print(f"Capabilities: {device.capabilities(verbose=True)}")

                # Check for both absolute axes and keys
                if evdev.ecodes.EV_ABS in caps and evdev.ecodes.EV_KEY in caps:
                    abs_info = caps.get(evdev.ecodes.EV_ABS, [])
                    # Look for typical gamepad axes
                    axes = [code for (code, info) in abs_info]
                    if all(code in axes for code in [self.config.x_axis, self.config.y_axis, self.config.yaw_axis]):
                        yaw_axis = pick_yaw_axis(axes, self.config.yaw_axis)
                        if yaw_axis != self.config.yaw_axis:
                            print(f"{device.name}: turning with the right stick (ABS_RX); "
                                  f"ABS_Z is a trigger on this pad")
                            self.config = dataclasses.replace(self.config, yaw_axis=yaw_axis)
                        absinfo = {}
                        for code, info in abs_info:
                            absinfo[code] = info
                        self.axis_ranges = {
                            self.config.x_axis: absinfo[self.config.x_axis],
                            self.config.y_axis: absinfo[self.config.y_axis],
                            self.config.yaw_axis: absinfo[self.config.yaw_axis],
                        }
                        print(f"Found suitable joystick: {device.name}")
                        joystick = device
                        break

            if not joystick:
                raise RuntimeError("No suitable joystick found")

            self.joystick = joystick
            print(f"Selected joystick: {joystick.name}")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize joystick: {e}")

    def _start_joystick_thread(self):
        """Start joystick polling thread."""
        self.joystick_runner = threading.Thread(target=self._run_joystick)
        self.joystick_runner.daemon = True
        self.joystick_runner.start()

    def start_custom_mode(self) -> bool:
        """Check if custom mode button is pressed."""
        joystick_triggered = self._joystick_pressed(self.config.custom_mode_button)
        with self._lock:
            triggered = (
                joystick_triggered
                or self._topic_custom_mode
                or self.keyboard_start_custom_mode
            )
            self._topic_custom_mode = False
            self.keyboard_start_custom_mode = False
            return triggered

    def start_rl_gait(self) -> bool:
        """Check if gait button is pressed."""
        joystick_triggered = self._joystick_pressed(self.config.rl_gait_button)
        with self._lock:
            triggered = (
                joystick_triggered
                or self._topic_rl_gait
                or self.keyboard_start_rl_gait
            )
            self._topic_rl_gait = False
            self.keyboard_start_rl_gait = False
            return triggered

    def kick_requested(self) -> bool:
        """A kick was asked for (keyboard 'k', remote Y) since the last call.
        Only tasks with a kick read it. A held Y counts once."""
        held = self._joystick_pressed(self.config.kick_button)
        with self._lock:
            joystick_triggered = held and not self._joystick_kick_held
            self._joystick_kick_held = held
            triggered = joystick_triggered or self._topic_kick or self.keyboard_kick
            self._topic_kick = False
            self.keyboard_kick = False
            return triggered

    def estop_requested(self) -> bool:
        """The operator's emergency stop (keyboard 'z', remote B) since the
        last call. BoosterRobotPortal ends the run in damping on it, whatever
        the task."""
        held = self._joystick_pressed(self.config.estop_button)
        with self._lock:
            triggered = held or self._topic_estop or getattr(self, "keyboard_estop", False)
            self._topic_estop = False
            self.keyboard_estop = False
            return triggered

    def _run_joystick(self):
        """Poll joystick events."""
        while self._running:
            try:
                # read one event
                event = self.joystick.read_one()
                if event:
                    if event.type == evdev.ecodes.EV_ABS:
                        self._handle_axis(event.code, event.value)
                else:
                    time.sleep(0.01)
            except Exception as e:
                if not self._running:  # If the exception was caused by shutdown, no need to log
                    break
                self._stop_motion("joystick read failed")
                if isinstance(e, OSError):  # unplugged: the keyboard still works
                    print(f"Joystick lost: {e}")
                    break
                print(f"Error in joystick polling loop: {e}")
                time.sleep(0.05)

    def _handle_axis(self, code: int, value: int):
        """Handle axis events."""
        with self._lock:
            if code == self.config.x_axis:
                self.vx = self._scale(value, self.config.max_vx, self.config.control_threshold, code)
                # print("value x:", self.vx)
            elif code == self.config.y_axis:
                self.vy = self._scale(value, self.config.max_vy, self.config.control_threshold, code)
                # print("value y:", self.vy)
            elif code == self.config.yaw_axis:
                self.vyaw = self._scale(value, self.config.max_vyaw, self.config.control_threshold, code)
                # print("value yaw:", self.vyaw)

    def _scale(self, value: float, max: float, threshold: float, axis_code: int) -> float:
        """Scale joystick input to velocity command using actual axis ranges."""
        absinfo = self.axis_ranges[axis_code]
        min_in = absinfo.min
        max_in = absinfo.max

        mapped_value = ((value - min_in) / (max_in - min_in) * 2 - 1) * max
        # print(f"Axis {axis_code}, value {value} min_in {min_in}, max_in {max_in}: {value} => {mapped_value}")

        if abs(mapped_value) < threshold:
            return 0.0
        return -mapped_value

    def get_vx_cmd(self) -> float:
        """Get forward velocity command."""
        with self._lock:
            return self.vx

    def get_vy_cmd(self) -> float:
        """Get lateral velocity command."""
        with self._lock:
            return self.vy

    def get_vyaw_cmd(self) -> float:
        """Get yaw velocity command."""
        with self._lock:
            return self.vyaw

    def close(self):
        """Clean up resources."""
        self._running = False
        # try restore stdin terminal settings if we changed them
        try:
            if getattr(self, "_stdin_tty", False) and getattr(self, "_old_termios", None) is not None:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old_termios)
        except Exception:
            pass
        if hasattr(self, "joystick") and getattr(self, "joystick") is not None:
            try:
                self.joystick.close()
            except Exception as e:
                print(f"Error closing joystick: {e}")
        if hasattr(self, "joystick_runner") and getattr(self, "joystick_runner") is not None:
            try:
                self.joystick_runner.join(timeout=1.0)
                if self.joystick_runner.is_alive():
                    print("Joystick thread didn't exit within the time limit")
            except Exception as e:
                print(f"Error waiting for joystick thread to end: {e}")
        if hasattr(self, "keyboard_runner") and getattr(self, "keyboard_runner") is not None:
            try:
                self.keyboard_runner.join(timeout=1.0)
                if self.keyboard_runner.is_alive():
                    print("Keyboard thread didn't exit within the time limit")
            except Exception as e:
                print(f"Error waiting for keyboard thread to end: {e}")
        if hasattr(self, "ros_runner") and getattr(self, "ros_runner") is not None:
            try:
                self.ros_runner.join(timeout=1.0)
                if self.ros_runner.is_alive():
                    print("ROS topic thread didn't exit within the time limit")
            except Exception as e:
                print(f"Error waiting for ROS topic thread to end: {e}")
        if hasattr(self, "ros_node") and getattr(self, "ros_node") is not None:
            try:
                self.ros_node.destroy_node()
            except Exception as e:
                print(f"Error destroying ROS topic node: {e}")
        if hasattr(self, "ros_executor") and getattr(self, "ros_executor") is not None:
            try:
                self.ros_executor.shutdown()
            except Exception as e:
                print(f"Error shutting down ROS topic executor: {e}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
