import argparse
import sys

sys.path.append(".")

parser = argparse.ArgumentParser()
# require either --task or --list (mutually exclusive)
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--task", type=str, help="Name of the configuration file.")
group.add_argument("-l", "--list", action="store_true", dest="list_tasks",
                   default=False, help="list available tasks")

parser.add_argument("--mujoco", action="store_true", default=False,
                    help="deploy in mujoco simulation")
parser.add_argument(
    "--device", type=str, default="cpu",
    help="Device to run the evaluation on (e.g., 'cpu', 'cuda')")
parser.add_argument(
    "--exit-mode",
    choices=("walking", "damping", "prepare", "auto"),
    default=None,
    help="Robot mode to enter after controller exit (default: task config, walking); "
         "auto: PREP (stand) if the IMU says upright, damping if lying, falling or unknown",
)
parser.add_argument(
    "--max-speed", type=float, default=None, metavar="M_PER_S",
    help="speed at full stick, forward and sideways (default 1.0); the keyboard steps 0.1 up to it",
)
parser.add_argument(
    "--max-yaw", type=float, default=None, metavar="RAD_PER_S",
    help="turn rate at full stick (default 1.0)",
)
parser.add_argument(
    "--note", type=str, default=None,
    help="a line for the run's log: where and how it ran (\"gantry, new battery\")",
)
args = parser.parse_args()


def main():
    # load task registry and dispatch
    import pkgutil
    import tasks as tasks_pkg

    # auto-import all submodules under tasks (recursive) so they can register themselves
    for mod_info in pkgutil.walk_packages(tasks_pkg.__path__, prefix="tasks."):
        full_name = mod_info.name
        try:
            __import__(full_name)
        except Exception as e:
            raise e
    from booster_deploy.utils.registry import get_task, list_tasks

    if args.list_tasks:
        print("Available tasks:")
        for task_name, cfg in list_tasks().items():
            cls = type(cfg)
            full_cls = f"{cls.__module__}.{cls.__qualname__}"
            print(f"  {task_name}\t:\t{full_cls}")
        sys.exit(0)

    try:
        task_cfg = get_task(args.task)
    except KeyError:
        print(f"Unknown task '{args.task}'. Available tasks: {list(list_tasks().keys())}")
        sys.exit(1)

    # Set device for policy
    task_cfg.policy.device = args.device
    if args.exit_mode is not None:
        task_cfg.booster.exit_mode = args.exit_mode
    for name, value in (("--max-speed", args.max_speed), ("--max-yaw", args.max_yaw)):
        if value is not None and not 0.0 < value <= 2.0:
            parser.error(f"{name} must be in (0, 2], got {value}")
    if args.max_speed is not None:
        task_cfg.booster.remote_max_vx = args.max_speed
        task_cfg.booster.remote_max_vy = args.max_speed
    if args.max_yaw is not None:
        task_cfg.booster.remote_max_vyaw = args.max_yaw

    # decide how to run based on flags
    if args.mujoco:
        # run mujoco controller
        from booster_deploy.controllers.mujoco_controller import MujocoController

        MujocoController(task_cfg).run()
    else:
        # Every run on the robot leaves a record (booster_deploy/utils/run_log.py).
        from booster_deploy.utils import run_log

        log = run_log.start(args.task, sys.argv, args.note)
        ended = "ok"
        try:
            from booster_deploy.controllers.booster_robot_controller import BoosterRobotPortal
            with BoosterRobotPortal(task_cfg) as portal:
                portal.run()
                if portal.safety_abort_event.is_set():  # a fall, lost /low_state, a dead policy process
                    ended = "safety stop"
        except KeyboardInterrupt:
            ended = "keyboard interrupt"
            raise
        except SystemExit as e:
            ended = "ok" if e.code in (0, None) else f"exit {e.code}"
            raise
        except BaseException as e:
            ended = f"{type(e).__name__}: {e}"
            raise
        finally:
            if log is not None:
                log.finish(ended)


if __name__ == "__main__":
    main()
